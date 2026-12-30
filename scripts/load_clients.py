"""Charge dans PostgreSQL l'historique d'un échantillon de clients du jeu de test (jamais vus à l'entraînement).

Usage : DATABASE_URL=... uv run --all-groups python scripts/load_clients.py [nb_clients]
"""

import os
import sys
from pathlib import Path

from psycopg.types.json import Jsonb

from credit_scoring.api.storage import Storage
from credit_scoring.modeling import load_dataset, split

DATA = Path(os.environ.get("FEATURES_PATH", Path(__file__).resolve().parents[1] / "data/processed/features.parquet"))


def main(n: int = 5000) -> None:
    X, y = load_dataset(DATA)
    X_test = split(X, y)[1].head(n)
    storage = Storage(os.environ["DATABASE_URL"], timeout_s=10)
    storage.open()
    storage.ensure_schema()
    with storage.pool.connection() as conn, conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO clients VALUES (%s, %s) ON CONFLICT (client_id) DO UPDATE SET features = EXCLUDED.features",
            ((int(i), Jsonb({k: float(v) for k, v in r.items() if v == v})) for i, r in X_test.iterrows()),
        )
    storage.close()
    print(f"{len(X_test)} clients chargés")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5000)
