"""Chargement du modèle ONNX (créé par ``scripts/export_onnx.py``) et calcul du score."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort


@dataclass
class ScoringModel:
    session: ort.InferenceSession
    threshold: float
    features: list[str]
    monitored_features: list[str]
    version: str

    @classmethod
    def load(cls, model_dir: Path) -> ScoringModel:
        meta = json.loads((model_dir / "metadata.json").read_text())
        options = ort.SessionOptions()
        # Un client à la fois : un seul fil suffit, et les requêtes simultanées ne se disputent pas le processeur
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(model_dir / "model.onnx", options, providers=["CPUExecutionProvider"])
        return cls(session, meta["threshold"], meta["features"], meta["monitored_features"], meta["version"])

    def predict_proba(self, row: np.ndarray) -> float:
        """``row`` : une ligne float32, variables dans l'ordre de ``features``."""
        return float(self.session.run(["probabilities"], {"features": row})[0][0, 1])

    def decision(self, proba: float) -> str:
        return "refusé" if proba >= self.threshold else "accordé"
