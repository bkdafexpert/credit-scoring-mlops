"""Demandes de crédit simulées à partir de clients du jeu de test, jamais vus à l'entraînement."""

import numpy as np
import pandas as pd

from credit_scoring.api.preprocessing import CONTRATS, ETUDES, JOURS_PAR_AN

REQUIRED = ["AMT_ANNUITY", "AMT_GOODS_PRICE", "CNT_FAM_MEMBERS"]


def _nullable(value: float) -> float | None:
    return None if np.isnan(value) else float(value)


def demande_from_features(client_id: int, r: pd.Series) -> dict:
    """Retrouve la demande d'origine à partir des variables du modèle."""
    return {
        "client_id": client_id,
        "genre": "F" if r["CODE_GENDER"] else "M",
        "age": -float(r["DAYS_BIRTH"]) / JOURS_PAR_AN,
        "anciennete_emploi": None if np.isnan(r["DAYS_EMPLOYED"]) else -float(r["DAYS_EMPLOYED"]) / JOURS_PAR_AN,
        "revenu_annuel": float(r["AMT_INCOME_TOTAL"]),
        "montant_credit": float(r["AMT_CREDIT"]),
        "annuite": float(r["AMT_ANNUITY"]),
        "prix_bien": float(r["AMT_GOODS_PRICE"]),
        "nb_enfants": int(r["CNT_CHILDREN"]),
        "nb_personnes_foyer": int(r["CNT_FAM_MEMBERS"]),
        "niveau_etudes": next(k for k, v in ETUDES.items() if r[f"NAME_EDUCATION_TYPE_{v}"]),
        "type_contrat": next(k for k, v in CONTRATS.items() if r[f"NAME_CONTRACT_TYPE_{v}"]),
        "score_externe_1": _nullable(r["EXT_SOURCE_1"]),
        "score_externe_2": _nullable(r["EXT_SOURCE_2"]),
        "score_externe_3": _nullable(r["EXT_SOURCE_3"]),
    }


def new_partner(demande: dict) -> dict:
    """Client apporté par un nouveau partenaire : inconnu, crédit 30 % plus élevé, score externe 3 non transmis."""
    amounts = {k: demande[k] * 1.3 for k in ("montant_credit", "annuite", "prix_bien")}
    return demande | amounts | {"client_id": None, "score_externe_3": None}
