"""Exporte le modèle champion du registre MLflow (partie 1) vers ``models/``, sans dépendance à MLflow.

Usage : uv run --all-groups python scripts/export_model.py <dossier de l'artefact MLflow>
"""

import json
import sys
from pathlib import Path

import cloudpickle
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
N_MONITORED = 30


def main(artifact_dir: Path) -> None:
    with open(artifact_dir / "python_model.pkl", "rb") as file:
        champion = cloudpickle.load(file)
    gain = pd.Series(champion.estimator.booster_.feature_importance("gain"), index=champion.features)
    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    joblib.dump(champion.estimator, out / "model.joblib", compress=3)
    metadata = {
        "version": "1",
        "source": "models:/credit-scoring@champion",
        "threshold": champion.threshold,
        "monitored_features": gain.nlargest(N_MONITORED).index.tolist(),
        "features": champion.features,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(champion.features)} variables, seuil {champion.threshold}, {out / 'model.joblib'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
