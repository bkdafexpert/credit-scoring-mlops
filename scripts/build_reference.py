"""Construit ``models/reference.json``, la référence du suivi en production.

- Variables : jeu d'entraînement du modèle.
- Score : clients du jeu de test. Sur ses propres données d'entraînement, le modèle est trop sûr de lui et fausserait la
  comparaison. Les clients utilisés par la simulation de trafic en sont exclus.

Usage : uv run --all-groups python scripts/build_reference.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd

from credit_scoring.api.model import ScoringModel
from credit_scoring.modeling import load_dataset, split
from credit_scoring.monitoring import build_reference

ROOT = Path(__file__).resolve().parents[1]
N_SIMULATED = 5000  # clients chargés par scripts/load_clients.py


def main() -> None:
    model = ScoringModel.load(ROOT / "models")
    X_train, X_test, *_ = split(*load_dataset(ROOT / "data/processed/features.parquet"))
    held_out = X_test.iloc[N_SIMULATED:].sample(20_000, random_state=0)
    scores = pd.Series(joblib.load(ROOT / "models/model.joblib").predict_proba(held_out[model.features])[:, 1])
    reference = build_reference(X_train[model.monitored_features], scores)
    reference |= {"n_features": len(X_train), "n_score": len(scores), "model_version": model.version}
    reference["refusal_rate"] = float((scores >= model.threshold).mean())
    out = ROOT / "models/reference.json"
    out.write_text(json.dumps(reference, indent=1) + "\n")
    print(
        f"{len(X_train)} clients d'entraînement, {len(scores)} scores, refus {reference['refusal_rate']:.1%} -> {out}"
    )


if __name__ == "__main__":
    main()
