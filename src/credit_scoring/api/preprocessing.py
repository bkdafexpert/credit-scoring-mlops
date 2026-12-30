"""Transforme une demande de crédit en variables du modèle.

Reprend les formules de ``credit_scoring.features.application`` pour que l'API calcule exactement les mêmes variables
qu'à l'entraînement. Une variable inconnue vaut NaN, que LightGBM sait traiter.
"""

import numpy as np
import pandas as pd

from credit_scoring.api.schemas import DemandeCredit

JOURS_PAR_AN = 365.25
# Codes issus de pd.factorize à l'entraînement (ordre d'apparition dans application_train)
GENRE = {"M": 0, "F": 1}
ETUDES = {
    "secondaire_inferieur": "Lower_secondary",
    "secondaire": "Secondary_secondary_special",
    "superieur_incomplet": "Incomplete_higher",
    "superieur": "Higher_education",
    "doctorat": "Academic_degree",
}
CONTRATS = {"classique": "Cash_loans", "renouvelable": "Revolving_loans"}


def request_features(demande: DemandeCredit) -> dict[str, float]:
    """Variables que la demande détermine à elle seule."""
    birth = -round(demande.age * JOURS_PAR_AN)
    sans_emploi = demande.anciennete_emploi is None
    employed = np.nan if sans_emploi else -round(demande.anciennete_emploi * JOURS_PAR_AN)
    features = {
        "CODE_GENDER": GENRE[demande.genre],
        "DAYS_BIRTH": birth,
        "DAYS_EMPLOYED": employed,
        "DAYS_EMPLOYED_ANOM": int(sans_emploi),
        "AMT_INCOME_TOTAL": demande.revenu_annuel,
        "AMT_CREDIT": demande.montant_credit,
        "AMT_ANNUITY": demande.annuite,
        "AMT_GOODS_PRICE": demande.prix_bien,
        "CNT_CHILDREN": demande.nb_enfants,
        "CNT_FAM_MEMBERS": demande.nb_personnes_foyer,
        "DAYS_EMPLOYED_PERC": employed / birth,
        "INCOME_CREDIT_PERC": demande.revenu_annuel / demande.montant_credit,
        "INCOME_PER_PERSON": demande.revenu_annuel / demande.nb_personnes_foyer,
        "ANNUITY_INCOME_PERC": demande.annuite / demande.revenu_annuel,
        "PAYMENT_RATE": demande.annuite / demande.montant_credit,
        "CREDIT_GOODS_PERC": demande.montant_credit / demande.prix_bien,
    }
    features |= {f"NAME_EDUCATION_TYPE_{v}": int(k == demande.niveau_etudes) for k, v in ETUDES.items()}
    features |= {f"NAME_CONTRACT_TYPE_{v}": int(k == demande.type_contrat) for k, v in CONTRATS.items()}
    for i in (1, 2, 3):  # score non fourni : on garde celui de l'historique, s'il existe
        score = getattr(demande, f"score_externe_{i}")
        if score is not None:
            features[f"EXT_SOURCE_{i}"] = score
    return features


def build_row(demande: DemandeCredit, history: dict | None, columns: list[str]) -> pd.DataFrame:
    """Une ligne dans l'ordre attendu par le modèle : historique du client, puis valeurs de la demande."""
    values = (history or {}) | request_features(demande)
    return pd.DataFrame([values]).reindex(columns=columns).astype("float32")
