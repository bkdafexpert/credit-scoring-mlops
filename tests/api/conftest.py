from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from credit_scoring.api.app import create_app
from credit_scoring.api.config import Settings

ROOT = Path(__file__).resolve().parents[2]
KEY = "cle-de-test"


class FakeStorage:
    """Remplace PostgreSQL dans les tests unitaires."""

    def __init__(self):
        self.clients, self.records, self.down = {}, [], False

    def open(self): ...
    def close(self): ...

    def ping(self):
        if self.down:
            raise ConnectionError("base arrêtée")

    def client_history(self, client_id):
        self.ping()
        return self.clients.get(client_id)

    def log(self, record):
        self.ping()
        self.records.append(record)


@pytest.fixture
def settings():
    return Settings(_env_file=None, app_env="test", api_key=KEY, model_dir=ROOT / "models", database_url=None)


@pytest.fixture
def storage():
    return FakeStorage()


@pytest.fixture
def client(settings, storage):
    with TestClient(create_app(settings, storage), headers={"X-API-Key": KEY}) as c:
        yield c


@pytest.fixture
def demande():
    return {
        "genre": "F",
        "age": 42,
        "anciennete_emploi": 8.5,
        "revenu_annuel": 180000,
        "montant_credit": 450000,
        "annuite": 24000,
        "prix_bien": 400000,
        "nb_enfants": 1,
        "nb_personnes_foyer": 3,
        "niveau_etudes": "superieur",
        "score_externe_2": 0.62,
        "score_externe_3": 0.55,
    }
