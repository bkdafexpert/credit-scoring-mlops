"""Envoie quelques clients du jeu de test au modèle servi par MLflow et affiche les décisions.

Prérequis (dans deux terminaux) :
    scripts/mlflow_server.sh
    MLFLOW_TRACKING_URI=http://127.0.0.1:5050 MLFLOW_EXPERIMENT_ID=1 uv run mlflow models serve \
        -m "models:/credit-scoring@champion" --env-manager local -p 5001
(MLFLOW_EXPERIMENT_ID = expérience « credit-scoring » : chaque requête y est tracée, onglet Traces.)
Puis :
    uv run python scripts/test_serving.py [nb_clients]
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
import requests

from credit_scoring.metrics import business_cost
from credit_scoring.modeling import load_dataset, split

ROOT = Path(__file__).resolve().parents[1]
URL = os.environ.get("SERVING_URL", "http://127.0.0.1:5001/invocations")


def main(n: int = 10) -> None:
    X, y = load_dataset(ROOT / "data" / "processed" / "features.parquet")
    _, X_test, _, y_test = split(X, y)
    sample = X_test.head(n).astype("float64")
    # orient="split" + to_json : les NaN deviennent null, comme dans une vraie requête JSON
    payload = {"dataframe_split": json.loads(sample.to_json(orient="split"))}
    response = requests.post(URL, json=payload, timeout=30)
    response.raise_for_status()
    predictions = pd.DataFrame(response.json()["predictions"], index=sample.index)
    predictions["TARGET_reel"] = y_test.head(n).to_numpy()
    print(f"POST {URL} -> HTTP {response.status_code}\n")
    print(predictions.to_string())
    cost = business_cost(predictions["TARGET_reel"], predictions["prediction"])
    print(f"\nCoût métier sur ces {n} clients : {cost:.3f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
