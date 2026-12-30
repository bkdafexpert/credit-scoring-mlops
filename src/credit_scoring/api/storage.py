"""Stockage PostgreSQL : historique des clients (lecture) et journal des appels en production (écriture)."""

import threading

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

SCHEMA = """
CREATE TABLE IF NOT EXISTS clients (
    client_id BIGINT PRIMARY KEY,
    features  JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    request_id    UUID NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    status_code   SMALLINT NOT NULL,
    client_id     BIGINT,
    has_history   BOOLEAN,
    request       JSONB,             -- demande reçue
    features      JSONB,             -- variables suivies pour le drift (les plus importantes du modèle)
    score         DOUBLE PRECISION,
    decision      TEXT,
    threshold     DOUBLE PRECISION,
    model_version TEXT,
    inference_ms  DOUBLE PRECISION,  -- calcul du score seul
    latency_ms    DOUBLE PRECISION NOT NULL,  -- traitement complet de la requête par l'API
    error         TEXT
);
CREATE INDEX IF NOT EXISTS predictions_created_at_idx ON predictions (created_at);
"""
COLUMNS = (
    "request_id", "status_code", "client_id", "has_history", "request", "features", "score", "decision",
    "threshold", "model_version", "inference_ms", "latency_ms", "error",
)  # fmt: skip
INSERT = f"INSERT INTO predictions ({', '.join(COLUMNS)}) VALUES ({', '.join(f'%({c})s' for c in COLUMNS)})"  # noqa: S608


class Storage:
    def __init__(self, database_url: str, timeout_s: float = 2.0):
        self.pool = ConnectionPool(
            database_url, min_size=1, max_size=5, timeout=timeout_s, open=False, check=ConnectionPool.check_connection,
            kwargs={"row_factory": dict_row, "connect_timeout": max(2, round(timeout_s))},
        )  # fmt: skip
        self._schema_ready = False
        self._lock = threading.Lock()

    def open(self) -> None:
        self.pool.open(wait=False)  # l'API démarre même si la base est momentanément indisponible

    def close(self) -> None:
        self.pool.close()

    def ensure_schema(self) -> None:
        with self._lock:
            if not self._schema_ready:
                with self.pool.connection() as conn:
                    conn.execute(SCHEMA)
                self._schema_ready = True

    def ping(self) -> None:
        with self.pool.connection() as conn:
            conn.execute("SELECT 1")

    def client_history(self, client_id: int) -> dict | None:
        self.ensure_schema()
        with self.pool.connection() as conn:
            row = conn.execute("SELECT features FROM clients WHERE client_id = %s", (client_id,)).fetchone()
        return row["features"] if row else None

    def log(self, record: dict) -> None:
        self.ensure_schema()
        params = {c: record.get(c) for c in COLUMNS}
        for col in ("request", "features"):
            params[col] = None if params[col] is None else Jsonb(params[col])
        with self.pool.connection() as conn:
            conn.execute(INSERT, params)
