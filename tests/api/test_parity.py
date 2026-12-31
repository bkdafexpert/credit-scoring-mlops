"""L'API doit donner le même score que le modèle LightGBM d'origine, malgré la conversion en ONNX."""

from pathlib import Path

import joblib
import numpy as np
import pytest

from credit_scoring.api.model import ScoringModel
from credit_scoring.api.preprocessing import build_row
from credit_scoring.api.schemas import DemandeCredit
from credit_scoring.simulation import REQUIRED, demande_from_features

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data/processed/features.parquet"
sans_donnees = pytest.mark.skipif(not FEATURES.exists(), reason="données Home Credit absentes")


@pytest.fixture(scope="module")
def model():
    return ScoringModel.load(ROOT / "models")


@pytest.fixture(scope="module")
def original():
    return joblib.load(ROOT / "models/model.joblib")


@pytest.fixture(scope="module")
def held_out():
    from credit_scoring.modeling import load_dataset, split

    return split(*load_dataset(FEATURES))[1]


def onnx_scores(model, rows):
    return model.session.run(["probabilities"], {"features": rows})[0][:, 1]


def test_meme_score_sur_des_lignes_tirees_des_seuils_du_modele(model, original):
    """Sans données client : chaque valeur est prise près d'un seuil de coupure des arbres, ou manquante."""
    rng = np.random.default_rng(0)
    trees = original.booster_.trees_to_dataframe().dropna(subset=["split_feature"])
    rows = np.full((3000, len(model.features)), np.nan, dtype=np.float32)
    for name, thresholds in trees.groupby("split_feature")["threshold"]:
        values = rng.choice(thresholds.to_numpy(dtype=float).clip(-1e30, 1e30), len(rows)) * rng.normal(
            1, 0.05, len(rows)
        )
        rows[:, original.booster_.feature_name().index(name)] = np.where(rng.random(len(rows)) < 0.2, np.nan, values)
    expected = original.booster_.predict(rows)
    assert expected.std() > 0.05  # les lignes parcourent bien des branches différentes
    np.testing.assert_allclose(onnx_scores(model, rows), expected, atol=1e-5)


@pytest.mark.data
@sans_donnees
def test_meme_decision_sur_tout_le_jeu_de_test(model, original, held_out):
    expected = original.booster_.predict(held_out[model.features].to_numpy(dtype=np.float32))
    actual = onnx_scores(model, held_out[model.features].to_numpy(dtype=np.float32))
    np.testing.assert_allclose(actual, expected, atol=1e-5)
    assert ((actual >= model.threshold) == (expected >= model.threshold)).all()


@pytest.mark.data
@sans_donnees
def test_meme_score_depuis_la_demande(model, original, held_out):
    X = held_out.dropna(subset=REQUIRED).head(500)
    expected = original.predict_proba(X[model.features])[:, 1]
    actual = []
    for (client_id, r), history in zip(X.iterrows(), X.to_dict("records"), strict=True):
        history = {k: v for k, v in history.items() if v == v}
        demande = DemandeCredit(**demande_from_features(int(client_id), r))
        actual.append(model.predict_proba(build_row(demande, history, model.features)))
    actual = np.array(actual)
    np.testing.assert_allclose(actual, expected, atol=1e-3)
    assert ((actual >= model.threshold) == (expected >= model.threshold)).all()
