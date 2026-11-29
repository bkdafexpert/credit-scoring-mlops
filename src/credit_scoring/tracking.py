"""Aides au suivi des expériences avec MLflow."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import mlflow
import numpy as np

from credit_scoring.metrics import FN_COST, FP_COST, THRESHOLDS, cost_by_threshold
from credit_scoring.modeling import CVResult, evaluate_cv

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050")
EXPERIMENT = "credit-scoring"
REGISTERED_MODEL = "credit-scoring"


def setup() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)


def cost_curve_figure(y_true, proba, title: str):
    costs = cost_by_threshold(y_true, proba)
    i = int(np.argmin(costs))
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(THRESHOLDS, costs)
    ax.axvline(THRESHOLDS[i], color="C3", ls="--", label=f"seuil optimal {THRESHOLDS[i]:.2f}")
    ax.axvline(0.5, color="grey", ls=":", label="seuil par défaut 0,5")
    ax.set(xlabel="Seuil de décision", ylabel="Coût métier moyen par client", title=title)
    ax.legend()
    fig.tight_layout()
    return fig


def log_cv_run(name: str, estimator, X, y, params: dict | None = None, tags: dict | None = None) -> CVResult:
    """Évalue un modèle en validation croisée et enregistre le run dans MLflow."""
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({"etape": "comparaison", "modele": type(estimator).__name__} | (tags or {}))
        mlflow.log_params({"fn_cost": FN_COST, "fp_cost": FP_COST, "n_train": len(y)} | (params or {}))
        result = evaluate_cv(estimator, X, y)
        mlflow.log_metrics(result.metrics)
        fig = cost_curve_figure(y, result.oof_proba, f"{name} — coût selon le seuil (hors pli)")
        mlflow.log_figure(fig, "cout_selon_seuil.png")
        plt.close(fig)
    return result
