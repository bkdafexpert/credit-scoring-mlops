"""L'API doit donner le même score que le modèle d'origine, sur de vrais clients du jeu de test."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_scoring.api.model import ScoringModel
from credit_scoring.api.preprocessing import build_row
from credit_scoring.api.schemas import DemandeCredit
from credit_scoring.simulation import REQUIRED, demande_from_features

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data/processed/features.parquet"
pytestmark = [pytest.mark.data, pytest.mark.skipif(not FEATURES.exists(), reason="données Home Credit absentes")]


def test_meme_score_que_le_modele_d_origine():
    from credit_scoring.modeling import load_dataset, split

    X, y = load_dataset(FEATURES)
    X = split(X, y)[1].dropna(subset=REQUIRED).head(500)
    model = ScoringModel.load(ROOT / "models")
    expected = model.estimator.predict_proba(X[model.features])[:, 1]
    rows = []
    for (client_id, r), history in zip(X.iterrows(), X.to_dict("records"), strict=True):
        history = {k: v for k, v in history.items() if v == v}
        rows.append(build_row(DemandeCredit(**demande_from_features(int(client_id), r)), history, model.features))
    actual = model.estimator.predict_proba(pd.concat(rows))[:, 1]
    np.testing.assert_allclose(actual, expected, atol=1e-3)
    assert ((actual >= model.threshold) == (expected >= model.threshold)).all()
