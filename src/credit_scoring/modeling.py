"""Chargement des données, découpage et évaluation des modèles en validation croisée."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from credit_scoring.features import ID, TARGET
from credit_scoring.metrics import best_threshold, business_cost

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_dataset(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Charge la table de features : X indexé par ``SK_ID_CURR``, y = ``TARGET``."""
    df = pd.read_parquet(path).set_index(ID)
    return df.drop(columns=TARGET), df[TARGET]


def split(X: pd.DataFrame, y: pd.Series):
    """Jeu de test (20 %, stratifié) mis de côté jusqu'à l'évaluation finale."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


@dataclass
class CVResult:
    """Métriques de validation croisée d'un modèle."""

    metrics: dict[str, float]
    oof_proba: np.ndarray = field(repr=False)
    threshold: float = 0.5


def evaluate_cv(estimator, X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> CVResult:
    """Validation croisée stratifiée avec, pour chaque pli, l'AUC, l'accuracy et le coût métier.

    Le coût métier est calculé au seuil par défaut (0,5) et au seuil optimal du pli. Les probabilités
    hors pli (out-of-fold) servent ensuite à choisir un seuil unique sur tout le jeu d'entraînement.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y))
    rows = []
    for train_idx, val_idx in cv.split(X, y):
        model = clone(estimator)
        start = time.perf_counter()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        fit_time = time.perf_counter() - start
        proba = model.predict_proba(X.iloc[val_idx])[:, 1]
        oof[val_idx] = proba
        y_val = y.iloc[val_idx]
        threshold, cost = best_threshold(y_val, proba)
        rows.append(
            {
                "business_cost": cost,
                "business_cost_05": business_cost(y_val, proba >= 0.5),
                "threshold": threshold,
                "auc": roc_auc_score(y_val, proba),
                "accuracy": accuracy_score(y_val, proba >= threshold),
                "accuracy_05": accuracy_score(y_val, proba >= 0.5),
                "fit_time": fit_time,
            }
        )
    folds = pd.DataFrame(rows)
    metrics = {f"cv_{k}_mean": float(v) for k, v in folds.mean().items()}
    metrics |= {f"cv_{k}_std": float(v) for k, v in folds.std().items() if k in {"business_cost", "auc"}}
    oof_threshold, oof_cost = best_threshold(y, oof)
    metrics |= {"oof_threshold": oof_threshold, "oof_business_cost": oof_cost, "oof_auc": roc_auc_score(y, oof)}
    return CVResult(metrics=metrics, oof_proba=oof, threshold=oof_threshold)
