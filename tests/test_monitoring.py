"""Suivi en production : le PSI détecte ce qu'il doit détecter, et rien d'autre."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from credit_scoring import monitoring as m


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def normal(rng):
    return pd.Series(rng.normal(size=20_000))


def test_psi_nul_sur_la_reference(normal):
    assert m.psi(m.summarize(normal), normal) == pytest.approx(0, abs=1e-9)


def test_meme_population_stable(normal, rng):
    assert m.level(m.psi(m.summarize(normal), pd.Series(rng.normal(size=1000)))) == "stable"


def test_population_decalee_en_alerte(normal, rng):
    assert m.level(m.psi(m.summarize(normal), pd.Series(rng.normal(1, size=1000)))) == "alerte"


def test_valeurs_manquantes_detectees(normal, rng):
    values = pd.Series(rng.normal(size=1000)).where(rng.random(1000) > 0.4)
    assert m.level(m.psi(m.summarize(normal), values)) == "alerte"


def test_variable_binaire_et_colonne_vide(rng):
    reference = m.summarize(pd.Series(rng.binomial(1, 0.3, 5000).astype(float)))
    assert m.psi(reference, pd.Series(rng.binomial(1, 0.3, 2000).astype(float))) < 0.01
    assert m.psi(reference, pd.Series([np.nan] * 300)) > 1


def test_valeur_sur_une_borne_insensible_a_l_arrondi():
    reference = m.summarize(pd.Series(np.repeat([1.0, 1.1, 1.2], 1000).astype("float32")))
    assert m.psi(reference, pd.Series(np.repeat([1.0, 1.1, 1.2], 100))) == pytest.approx(0, abs=1e-9)


def _rows(n, day=1, **values):
    base = {"created_at": datetime(2026, 1, day, 9, tzinfo=UTC), "status_code": 200, "has_history": True,
            "features": {"a": 0.0}, "score": 0.2, "decision": "accordé", "model_version": "1", "inference_ms": 1.0,
            "latency_ms": 5.0, "error": None}  # fmt: skip
    return [base | values for _ in range(n)]


FAILED = {"status_code": 422, "features": None, "score": None, "decision": None, "inference_ms": None}


def test_alertes_erreurs_latence_et_refus():
    rows = _rows(300) + _rows(90, 2) + _rows(10, 2, **FAILED) + _rows(100, 3, latency_ms=300.0)
    rows += _rows(300, 4, decision="refusé")
    calls, features = m.to_frame(rows)
    assert len(features) == len(calls) - 10
    messages = m.alerts(calls, pd.DataFrame(), {"refusal_rate": 0.05})
    assert [t[:5] for t in messages] == ["02/01", "03/01", "04/01"]
    assert "erreur" in messages[0]
    assert "latence" in messages[1]
    assert "refus" in messages[2]


def test_table_de_derive(normal, rng):
    reference = m.build_reference(pd.DataFrame({"a": normal, "b": normal}), normal)
    n = 1000
    features = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(2, size=n)})
    table = m.drift_table(reference, features, pd.Series(rng.normal(size=n)))
    assert table["variable"][0] == "b"
    assert table.set_index("variable")["niveau"].to_dict() == {"a": "stable", "b": "alerte", "score": "stable"}


def test_aucun_appel():
    calls, features = m.to_frame([])
    assert calls.empty
    assert features.empty
