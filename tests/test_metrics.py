import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from credit_scoring.metrics import best_threshold, business_cost, business_scorer, cost_by_threshold


def test_business_cost_penalise_10_fois_plus_les_faux_negatifs():
    y_true = [1, 1, 0, 0]
    assert business_cost(y_true, [0, 1, 0, 0]) == pytest.approx(10 / 4)  # 1 FN
    assert business_cost(y_true, [1, 1, 1, 0]) == pytest.approx(1 / 4)  # 1 FP
    assert business_cost(y_true, y_true) == 0


def test_cost_by_threshold_coherent_avec_business_cost():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    proba = rng.random(200)
    costs = cost_by_threshold(y, proba, thresholds=[0.3, 0.5])
    assert costs[0] == pytest.approx(business_cost(y, proba >= 0.3))
    assert costs[1] == pytest.approx(business_cost(y, proba >= 0.5))


def test_best_threshold_trouve_un_seuil_bas_quand_les_fn_coutent_cher():
    # Probabilités parfaitement séparées : un seuil entre 0.2 et 0.8 donne un coût nul
    y = np.array([0] * 90 + [1] * 10)
    proba = np.array([0.2] * 90 + [0.8] * 10)
    threshold, cost = best_threshold(y, proba)
    assert cost == 0
    assert 0.2 < threshold <= 0.8


def test_business_scorer_renvoie_l_oppose_du_cout():
    X = np.zeros((20, 1))
    y = np.array([0] * 18 + [1] * 2)
    model = DummyClassifier(strategy="prior").fit(X, y)
    # Proba constante 0.1 : au mieux on refuse tout (18 FP) ou on accepte tout (2 FN → 20) → 18 / 20
    assert business_scorer(model, X, y) == pytest.approx(-18 / 20)
