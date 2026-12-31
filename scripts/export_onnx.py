"""Convertit le modèle LightGBM exporté (``models/model.joblib``) au format ONNX utilisé par l'API.

Usage : uv run --all-groups python scripts/export_onnx.py
"""

from pathlib import Path

import joblib
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType

MODELS = Path(__file__).resolve().parents[1] / "models"


def main() -> None:
    estimator = joblib.load(MODELS / "model.joblib")
    inputs = [("features", FloatTensorType([None, estimator.n_features_in_]))]
    model = convert_lightgbm(estimator, initial_types=inputs, zipmap=False, target_opset=15)
    out = MODELS / "model.onnx"
    out.write_bytes(model.SerializeToString())
    print(f"{out} : {out.stat().st_size / 1e6:.1f} Mo")


if __name__ == "__main__":
    main()
