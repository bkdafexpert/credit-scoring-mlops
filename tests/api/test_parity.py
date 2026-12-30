"""L'API doit donner le même score que le modèle d'origine, sur de vrais clients du jeu de test."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_scoring.api.model import ScoringModel
from credit_scoring.api.preprocessing import CONTRATS, ETUDES, JOURS_PAR_AN, build_row
from credit_scoring.api.schemas import DemandeCredit

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data/processed/features.parquet"
pytestmark = [pytest.mark.data, pytest.mark.skipif(not FEATURES.exists(), reason="données Home Credit absentes")]


def _demande(client_id: int, r: pd.Series) -> DemandeCredit:
    def nullable(v):
        return None if np.isnan(v) else float(v)

    return DemandeCredit(
        client_id=client_id,
        genre="F" if r["CODE_GENDER"] else "M",
        age=-r["DAYS_BIRTH"] / JOURS_PAR_AN,
        anciennete_emploi=None if np.isnan(r["DAYS_EMPLOYED"]) else -r["DAYS_EMPLOYED"] / JOURS_PAR_AN,
        revenu_annuel=float(r["AMT_INCOME_TOTAL"]),
        montant_credit=float(r["AMT_CREDIT"]),
        annuite=float(r["AMT_ANNUITY"]),
        prix_bien=float(r["AMT_GOODS_PRICE"]),
        nb_enfants=int(r["CNT_CHILDREN"]),
        nb_personnes_foyer=int(r["CNT_FAM_MEMBERS"]),
        niveau_etudes=next(k for k, v in ETUDES.items() if r[f"NAME_EDUCATION_TYPE_{v}"]),
        type_contrat=next(k for k, v in CONTRATS.items() if r[f"NAME_CONTRACT_TYPE_{v}"]),
        score_externe_1=nullable(r["EXT_SOURCE_1"]),
        score_externe_2=nullable(r["EXT_SOURCE_2"]),
        score_externe_3=nullable(r["EXT_SOURCE_3"]),
    )


def test_meme_score_que_le_modele_d_origine():
    from credit_scoring.modeling import load_dataset, split

    X, y = load_dataset(FEATURES)
    X = split(X, y)[1].dropna(subset=["AMT_ANNUITY", "AMT_GOODS_PRICE", "CNT_FAM_MEMBERS"]).head(500)
    model = ScoringModel.load(ROOT / "models")
    expected = model.estimator.predict_proba(X[model.features])[:, 1]
    rows = []
    for (client_id, r), history in zip(X.iterrows(), X.to_dict("records"), strict=True):
        history = {k: v for k, v in history.items() if v == v}
        rows.append(build_row(_demande(int(client_id), r), history, model.features))
    actual = model.estimator.predict_proba(pd.concat(rows))[:, 1]
    np.testing.assert_allclose(actual, expected, atol=1e-3)
    assert ((actual >= model.threshold) == (expected >= model.threshold)).all()
