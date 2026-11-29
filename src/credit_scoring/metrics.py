"""Score métier : coût des erreurs de prédiction, avec un faux négatif 10 fois plus coûteux qu'un faux positif.

- Faux négatif (FN) : mauvais client prédit bon → crédit accordé, perte en capital.
- Faux positif (FP) : bon client prédit mauvais → crédit refusé, manque à gagner sur la marge.

Le coût est normalisé par le nombre de clients pour être comparable entre jeux de tailles différentes :
``coût = (10 × FN + 1 × FP) / n``. Plus il est bas, mieux c'est. La classe positive (1) est le défaut.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, make_scorer

FN_COST = 10
FP_COST = 1
THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)


def business_cost(y_true, y_pred, fn_cost: float = FN_COST, fp_cost: float = FP_COST) -> float:
    """Coût moyen par client des erreurs de classement."""
    _, fp, fn, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float((fn_cost * fn + fp_cost * fp) / len(y_true))


def cost_by_threshold(y_true, proba, thresholds=THRESHOLDS, fn_cost: float = FN_COST, fp_cost: float = FP_COST):
    """Coût métier pour chaque seuil de décision (``proba >= seuil`` → défaut prédit)."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    positives = y_true == 1
    costs = []
    for t in thresholds:
        pred = proba >= t
        fn = np.sum(positives & ~pred)
        fp = np.sum(~positives & pred)
        costs.append((fn_cost * fn + fp_cost * fp) / len(y_true))
    return np.asarray(costs)


def best_threshold(y_true, proba, thresholds=THRESHOLDS) -> tuple[float, float]:
    """Seuil qui minimise le coût métier, et ce coût minimal."""
    costs = cost_by_threshold(y_true, proba, thresholds)
    i = int(np.argmin(costs))
    return float(thresholds[i]), float(costs[i])


def _min_business_cost(y_true, proba) -> float:
    return best_threshold(y_true, proba)[1]


# Scorer scikit-learn pour GridSearchCV / RandomizedSearchCV / cross_validate : pour chaque pli, on cherche le
# meilleur seuil et on renvoie le coût minimal. « greater_is_better=False » : scikit-learn maximise l'opposé du coût.
business_scorer = make_scorer(_min_business_cost, response_method="predict_proba", greater_is_better=False)
