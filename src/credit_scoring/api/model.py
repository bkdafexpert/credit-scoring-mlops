"""Chargement du modèle exporté par ``scripts/export_model.py`` et calcul du score."""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd


@dataclass
class ScoringModel:
    estimator: object
    threshold: float
    features: list[str]
    monitored_features: list[str]
    version: str

    @classmethod
    def load(cls, model_dir: Path) -> ScoringModel:
        meta = json.loads((model_dir / "metadata.json").read_text())
        estimator = joblib.load(model_dir / "model.joblib")
        return cls(estimator, meta["threshold"], meta["features"], meta["monitored_features"], meta["version"])

    def predict_proba(self, row: pd.DataFrame) -> float:
        return float(self.estimator.predict_proba(row[self.features])[0, 1])

    def decision(self, proba: float) -> str:
        return "refusé" if proba >= self.threshold else "accordé"
