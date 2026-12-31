import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from credit_scoring.api import app as app_module
from credit_scoring.api.app import create_app
from credit_scoring.api.config import Settings
from credit_scoring.api.schemas import DemandeCredit
from credit_scoring.simulation import new_partner


def test_prediction(client, demande):
    r = client.post("/predict", json=demande)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probabilite_defaut"] <= 1
    assert body["decision"] == ("refusé" if body["probabilite_defaut"] >= body["seuil"] else "accordé")
    assert body["seuil"] == 0.46
    assert body["historique_utilise"] is False
    assert r.headers["X-Request-ID"] == body["request_id"]


def test_de_moins_bons_scores_externes_augmentent_le_risque(client, demande):
    bon = client.post("/predict", json=demande | {"score_externe_2": 0.8, "score_externe_3": 0.8}).json()
    mauvais = client.post("/predict", json=demande | {"score_externe_2": 0.05, "score_externe_3": 0.05}).json()
    assert mauvais["probabilite_defaut"] > bon["probabilite_defaut"]


def test_sans_emploi_accepte(client, demande):
    assert client.post("/predict", json=demande | {"anciennete_emploi": None}).status_code == 200


@pytest.mark.parametrize("champ", ["genre", "age", "anciennete_emploi", "revenu_annuel", "montant_credit", "annuite"])
def test_champ_obligatoire_manquant(client, demande, champ):
    del demande[champ]
    r = client.post("/predict", json=demande)
    assert r.status_code == 422
    assert r.json()["detail"][0]["champ"] == champ


@pytest.mark.parametrize(
    ("champ", "valeur"),
    [
        ("age", -5),
        ("age", 17),
        ("age", 130),
        ("age", "quarante"),
        ("age", "42"),
        ("age", True),
        ("revenu_annuel", 0),
        ("revenu_annuel", -1000),
        ("revenu_annuel", None),
        ("montant_credit", 0),
        ("nb_enfants", 1.5),
        ("genre", "X"),
        ("niveau_etudes", "bac"),
        ("score_externe_2", 1.2),
        ("client_id", -1),
        ("champ_inconnu", 1),
    ],
)
def test_valeur_invalide(client, demande, champ, valeur):
    r = client.post("/predict", json=demande | {champ: valeur})
    assert r.status_code == 422
    assert r.json()["detail"][0]["champ"] == champ


@pytest.mark.parametrize(
    "modif", [{"age": 20, "anciennete_emploi": 15}, {"annuite": 450000}, {"nb_enfants": 3, "nb_personnes_foyer": 3}]
)
def test_demande_incoherente(client, demande, modif):
    assert client.post("/predict", json=demande | modif).status_code == 422


@pytest.mark.parametrize("corps", ["", "{", "[]", '{"age": NaN}'])
def test_corps_illisible(client, corps):
    r = client.post("/predict", content=corps, headers={"Content-Type": "application/json"})
    assert r.status_code == 422


@pytest.mark.parametrize("cle", [None, "mauvaise", "clé"])
def test_cle_api_refusee(settings, storage, demande, cle):
    headers = {"X-API-Key": cle.encode()} if cle else {}
    with TestClient(create_app(settings, storage)) as c:
        assert c.post("/predict", json=demande, headers=headers).status_code == 401
    assert storage.records[0]["status_code"] == 401
    assert "request" not in storage.records[0]


def test_cle_obligatoire_en_production():
    with pytest.raises(ValidationError, match="API_KEY"):
        Settings(_env_file=None, app_env="production", api_key=None)


def test_historique_client(client, storage, demande):
    storage.clients[100001] = {"INSTAL_DPD_MEAN": 60.0, "EXT_SOURCE_1": 0.02}
    sans = client.post("/predict", json=demande).json()
    avec = client.post("/predict", json=demande | {"client_id": 100001}).json()
    assert avec["historique_utilise"] is True
    assert avec["probabilite_defaut"] > sans["probabilite_defaut"]


def test_client_inconnu_note_sans_historique(client, demande):
    body = client.post("/predict", json=demande | {"client_id": 999}).json()
    assert body["historique_utilise"] is False


def test_historique_indisponible(client, storage, demande):
    storage.down = True
    assert client.post("/predict", json=demande | {"client_id": 1}).status_code == 503


def test_panne_du_journal_sans_effet_sur_la_reponse(client, storage, demande):
    storage.down = True
    assert client.post("/predict", json=demande).status_code == 200


def test_appel_journalise(client, storage, demande):
    body = client.post("/predict", json=demande).json()
    record = storage.records[0]
    assert record["request_id"] == body["request_id"]
    assert record["status_code"] == 200
    assert record["score"] == pytest.approx(body["probabilite_defaut"], abs=1e-4)
    assert record["request"]["age"] == 42
    assert len(record["features"]) == 30
    assert 0 < record["inference_ms"] <= record["latency_ms"]


def test_erreur_de_validation_journalisee_sans_les_valeurs(client, storage, demande):
    client.post("/predict", json=demande | {"age": -5})
    record = storage.records[0]
    assert record["status_code"] == 422
    assert record["error"] == "validation : age"
    assert "request" not in record


def test_erreur_interne(client, storage, demande, monkeypatch):
    monkeypatch.setattr(client.app.state.model, "predict_proba", lambda row: 1 / 0)
    r = client.post("/predict", json=demande)
    assert r.status_code == 500
    assert "ZeroDivision" not in r.text
    assert storage.records[0]["error"] == "ZeroDivisionError"


def test_modele_charge_une_seule_fois(settings, storage, demande, monkeypatch):
    calls = []
    original = app_module.ScoringModel.load
    monkeypatch.setattr(app_module.ScoringModel, "load", lambda d: calls.append(d) or original(d))
    with TestClient(create_app(settings, storage), headers={"X-API-Key": "cle-de-test"}) as c:
        for _ in range(3):
            c.post("/predict", json=demande)
    assert len(calls) == 1


def test_health(client, storage):
    expected = {"statut": "ok", "commit": "local", "version_modele": "1", "base_de_donnees": "ok"}
    assert client.get("/health").json() == expected
    storage.down = True
    assert client.get("/health").json()["base_de_donnees"] == "indisponible"
    assert storage.records == []


def test_nouveau_partenaire_est_une_demande_valide(demande):
    result = DemandeCredit(**new_partner(demande | {"client_id": 7}))
    assert (result.client_id, result.score_externe_3) == (None, None)


def test_health_indique_le_commit_deploye(settings, storage, monkeypatch, tmp_path):
    monkeypatch.setattr("credit_scoring.api.app.COMMIT_FILE", tmp_path / "COMMIT")
    with TestClient(create_app(settings, storage)) as c:
        assert c.get("/health").json()["commit"] == "local"
    (tmp_path / "COMMIT").write_text("abc123\n")
    with TestClient(create_app(settings, storage)) as c:
        assert c.get("/health").json()["commit"] == "abc123"
