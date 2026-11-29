#!/usr/bin/env bash
# Serveur de suivi MLflow local : base SQLite (runs + model registry) et artefacts dans mlartifacts/.
# Interface web : http://127.0.0.1:5050 (le port 5000 est pris par AirPlay sur macOS).
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --artifacts-destination ./mlartifacts \
  --host 127.0.0.1 --port "${MLFLOW_PORT:-5050}"
