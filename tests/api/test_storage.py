"""Tests d'intégration avec un vrai PostgreSQL (lancés par Docker Compose et la CI)."""

import os

import pytest
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from credit_scoring.api.app import create_app
from credit_scoring.api.storage import Storage

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = [pytest.mark.postgres, pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL non définie")]


@pytest.fixture
def pg():
    if "test" not in URL.rsplit("/", 1)[-1]:
        pytest.fail("la base de test doit contenir « test » dans son nom : ses tables sont vidées")
    storage = Storage(URL, timeout_s=10)
    storage.open()
    storage.ensure_schema()
    with storage.pool.connection() as conn:
        conn.execute("TRUNCATE clients, predictions")
    yield storage
    storage.close()


def test_appel_enregistre_en_base(settings, pg, demande):
    with pg.pool.connection() as conn:
        conn.execute("INSERT INTO clients VALUES (7, %s)", (Jsonb({"INSTAL_DPD_MEAN": 3.0}),))
    with TestClient(create_app(settings, Storage(URL, 10)), headers={"X-API-Key": "cle-de-test"}) as c:
        assert c.get("/health").json()["base_de_donnees"] == "ok"
        body = c.post("/predict", json=demande | {"client_id": 7}).json()
        c.post("/predict", json=demande | {"age": -5})
    assert body["historique_utilise"] is True
    with pg.pool.connection() as conn:
        ok, ko = conn.execute("SELECT * FROM predictions ORDER BY id").fetchall()
    assert (str(ok["request_id"]), ok["client_id"], ok["status_code"]) == (body["request_id"], 7, 200)
    assert ok["features"]["INSTAL_DPD_MEAN"] == 3.0
    assert ko["status_code"] == 422
    assert ko["request"] is None


def test_base_injoignable(settings, demande):
    down = Storage("postgresql://x:x@127.0.0.1:1/x_test", timeout_s=0.2)
    with TestClient(create_app(settings, down), headers={"X-API-Key": "cle-de-test"}) as c:
        assert c.get("/health").json()["base_de_donnees"] == "indisponible"
        assert c.post("/predict", json=demande).status_code == 200
        assert c.post("/predict", json=demande | {"client_id": 7}).status_code == 503
