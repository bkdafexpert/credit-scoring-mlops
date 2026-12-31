"""Prépare la base pour Grafana : calcule la dérive (table ``drift``) et crée un compte de lecture seule.

Grafana ne sait pas calculer un PSI : ce script le fait avec le même code que le notebook. À relancer chaque jour.
Usage : DATABASE_URL=... GRAFANA_DB_PASSWORD=... uv run --all-groups python scripts/setup_grafana.py
"""

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.rows import dict_row

from credit_scoring import monitoring as m

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = """
CREATE TABLE IF NOT EXISTS drift (
    debut TIMESTAMPTZ NOT NULL, jours SMALLINT NOT NULL, variable TEXT NOT NULL, psi DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (debut, jours, variable)
)
"""
# Ni client_id, ni request, ni features : Grafana ne peut pas lire les données des clients
COLUMNS = "id, created_at, status_code, has_history, score, decision, model_version, inference_ms, latency_ms, error"


def main() -> None:
    reference = json.loads((ROOT / "models/reference.json").read_text())
    with psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row) as conn:
        first, last = (
            conn.execute("SELECT min(created_at) AS a, max(created_at) AS b FROM predictions").fetchone().values()
        )
        start = datetime(first.year, first.month, first.day, tzinfo=UTC)
        rows = []
        for days in (1, 7):
            debut = start
            while debut <= last:
                params = {"start": debut, "end": debut + timedelta(days=days)}
                calls, features = m.to_frame(conn.execute(m.QUERY, params).fetchall())
                if len(features) >= m.MIN_ROWS:
                    table = m.drift_table(reference, features, calls.loc[features.index, m.SCORE])
                    rows += [(debut, days, r.variable, r.psi) for r in table.itertuples()]
                debut += timedelta(days=days)
        conn.execute(SCHEMA)
        conn.execute("DELETE FROM drift")
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO drift VALUES (%s, %s, %s, %s)", rows)
        if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname = 'grafana'").fetchone():
            conn.execute("CREATE ROLE grafana LOGIN")
        password = sql.Literal(os.environ["GRAFANA_DB_PASSWORD"])
        conn.execute(sql.SQL("ALTER ROLE grafana PASSWORD {}").format(password))
        conn.execute(f"GRANT SELECT ({COLUMNS}) ON predictions TO grafana")
        conn.execute("GRANT SELECT ON drift TO grafana")
    print(f"{len(rows)} mesures de dérive enregistrées")


if __name__ == "__main__":
    main()
