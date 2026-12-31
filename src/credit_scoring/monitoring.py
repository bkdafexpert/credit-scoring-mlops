"""Suivi en production : dérive des variables et du score (PSI), erreurs et latence.

La référence est un résumé par tranches (``models/reference.json``) : aucune donnée individuelle n'y figure, elle peut
donc accompagner le modèle partout, y compris dans le tableau de bord en ligne.
"""

import numpy as np
import pandas as pd

# Repères usuels du PSI en scoring crédit
PSI_WATCH, PSI_ALERT = 0.10, 0.25
MIN_ROWS = 200  # en dessous, le PSI mesure surtout le hasard de l'échantillon
MAX_ERROR_RATE = 0.05
MAX_P95_MS = 100.0
MAX_REFUSAL_GAP = 0.10  # écart au taux de refus de référence
SCORE = "score"
# Ni identifiant client ni demande brute : le suivi n'en a pas besoin (minimisation, RGPD)
QUERY = """
SELECT created_at, status_code, has_history, features, score, decision, model_version, inference_ms, latency_ms, error
FROM predictions WHERE created_at >= %(start)s AND created_at < %(end)s ORDER BY created_at
"""


def _shares(values: pd.Series, edges: list[float]) -> np.ndarray:
    """Part des valeurs dans chaque tranche ; la dernière case compte les valeurs manquantes."""
    x = values.to_numpy(dtype=float, na_value=np.nan)
    known = x[~np.isnan(x)]
    bounds = np.array(edges, dtype=float)
    bounds = bounds + 1e-6 * np.abs(bounds)  # float32 : une valeur égale à une borne reste dans la même tranche
    counts = np.bincount(np.searchsorted(bounds, known, side="left"), minlength=len(edges) + 1)
    return np.append(counts, len(x) - len(known)) / len(x)


def summarize(values: pd.Series, bins: int = 10) -> dict:
    """Résume une variable par ses déciles (moins de tranches si des valeurs se répètent)."""
    edges = np.unique(values.dropna().quantile(np.linspace(0, 1, bins + 1)[1:-1])).tolist()
    return {"edges": edges, "shares": _shares(values, edges).tolist()}


def build_reference(features: pd.DataFrame, scores: pd.Series) -> dict:
    return {"features": {c: summarize(features[c]) for c in features}, SCORE: summarize(scores)}


def psi(reference: dict, values: pd.Series) -> float:
    """Population Stability Index : 0 = même répartition que la référence."""
    expected = np.clip(reference["shares"], 1e-4, None)
    actual = np.clip(_shares(values, reference["edges"]), 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def level(value: float) -> str:
    return "alerte" if value >= PSI_ALERT else "à surveiller" if value >= PSI_WATCH else "stable"


def to_frame(rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sépare les appels (une ligne chacun) et les variables suivies des appels réussis."""
    calls = pd.DataFrame(rows)
    if calls.empty:
        return calls, pd.DataFrame()
    calls["jour"] = calls["created_at"].dt.date
    scored = calls[calls["features"].notna() & calls[SCORE].notna()]
    features = pd.DataFrame(scored["features"].tolist(), index=scored.index).astype(float)
    return calls.drop(columns="features"), features


def drift_table(reference: dict, features: pd.DataFrame, scores: pd.Series) -> pd.DataFrame:
    """PSI de chaque variable et du score, du plus fort au plus faible."""
    rows = [
        {
            "variable": name,
            "psi": psi(ref, features[name]),
            "manquants_reference": ref["shares"][-1],
            "manquants_production": float(features[name].isna().mean()),
        }
        for name, ref in reference["features"].items()
    ]
    rows.append(
        {"variable": SCORE, "psi": psi(reference[SCORE], scores), "manquants_reference": 0.0,
         "manquants_production": 0.0}
    )  # fmt: skip
    table = pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)
    table["niveau"] = table["psi"].map(level)
    return table


def daily_health(calls: pd.DataFrame) -> pd.DataFrame:
    """Volume, taux d'erreur et latences par jour. Les refus d'authentification comptent comme des erreurs."""
    days = calls.groupby("jour")
    return pd.DataFrame(
        {
            "appels": days.size(),
            "taux_erreur": days["status_code"].agg(lambda s: (s >= 400).mean()),
            "latence_p50": days["latency_ms"].median(),
            "latence_p95": days["latency_ms"].quantile(0.95),
            "inference_p50": days["inference_ms"].median(),
            "inference_p95": days["inference_ms"].quantile(0.95),
            "taux_refus": days["decision"].agg(lambda s: (s.dropna() == "refusé").mean()),
        }
    )


def alerts(calls: pd.DataFrame, drift: pd.DataFrame, reference: dict) -> list[str]:
    """Anomalies à traiter, en clair."""
    usual = reference["refusal_rate"]
    messages = []
    for day, row in daily_health(calls).iterrows():
        if row["taux_erreur"] > MAX_ERROR_RATE:
            messages.append(f"{day:%d/%m} : {row['taux_erreur']:.0%} d'appels en erreur (seuil {MAX_ERROR_RATE:.0%})")
        if row["latence_p95"] > MAX_P95_MS:
            messages.append(f"{day:%d/%m} : latence p95 de {row['latence_p95']:.0f} ms (seuil {MAX_P95_MS:.0f} ms)")
        if row["appels"] >= MIN_ROWS and abs(row["taux_refus"] - usual) > MAX_REFUSAL_GAP:
            messages.append(f"{day:%d/%m} : {row['taux_refus']:.0%} de refus, contre {usual:.0%} attendus")
    if drift.empty:
        return messages
    drifted = drift[drift["niveau"] == "alerte"]
    if SCORE in set(drifted["variable"]):
        messages.append("La répartition des scores a changé par rapport à la référence")
    names = [v for v in drifted["variable"] if v != SCORE]
    if names:
        messages.append(f"{len(names)} variable(s) en dérive forte : {', '.join(names[:5])}{'…' * (len(names) > 5)}")
    return messages
