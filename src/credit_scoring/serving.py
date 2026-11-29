"""Modèle MLflow « pyfunc » qui embarque le seuil métier.

Le modèle scikit-learn / LightGBM ne renvoie qu'une probabilité ; la décision dépend du seuil optimisé sur le coût
métier. Pour que le seuil voyage avec le modèle dans le registre et au serving, on enveloppe le tout dans un
``PythonModel`` : une requête renvoie la probabilité de défaut et la décision (crédit accordé ou refusé).

Chaque appel à ``predict`` produit une trace MLflow (destination : ``MLFLOW_TRACKING_URI`` et
``MLFLOW_EXPERIMENT_ID``) avec un span racine pour la requête et un span enfant pour le calcul de la probabilité.
"""

from __future__ import annotations

import mlflow
import pandas as pd
from mlflow.entities import SpanType


class CreditScoringModel(mlflow.pyfunc.PythonModel):
    def __init__(self, estimator, threshold: float, features: list[str]):
        self.estimator = estimator
        self.threshold = float(threshold)
        self.features = list(features)

    @mlflow.trace(name="credit_scoring.predict", span_type=SpanType.CHAIN)
    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        # Entrées explicites : les lignes clients indexées par SK_ID_CURR, plutôt que `context`
        span = mlflow.get_current_active_span()  # None si le traçage est désactivé
        if span:
            span.set_inputs({"clients": model_input.to_dict(orient="index")})
        mlflow.update_current_trace(
            metadata={
                "modele": type(self.estimator).__name__,
                "seuil": f"{self.threshold:.2f}",
                "n_features": str(len(self.features)),
            },
            request_preview=f"{len(model_input)} client(s) : {_ids(model_input.index)}",
        )

        missing = set(self.features) - set(model_input.columns)
        if missing:
            raise ValueError(f"Colonnes manquantes : {sorted(missing)[:10]}…")
        with mlflow.start_span(name="predict_proba", span_type=SpanType.TOOL) as proba_span:
            proba_span.set_inputs({"n_clients": len(model_input), "estimateur": type(self.estimator).__name__})
            proba = self.estimator.predict_proba(model_input[self.features])[:, 1]
            proba_span.set_outputs({"proba_defaut": proba.tolist()})
        prediction = (proba >= self.threshold).astype(int)
        result = pd.DataFrame(
            {
                "proba_defaut": proba,
                "prediction": prediction,
                "decision": pd.Series(prediction).map({0: "accordé", 1: "refusé"}).to_numpy(),
                "seuil": self.threshold,
            },
            index=model_input.index,
        )

        if span:
            span.set_outputs({"predictions": result.to_dict(orient="index")})
        refused = int(prediction.sum())
        mlflow.update_current_trace(response_preview=f"{refused} refusé(s), {len(result) - refused} accordé(s)")
        return result


def _ids(index: pd.Index, limit: int = 5) -> str:
    ids = ", ".join(map(str, index[:limit]))
    return ids + (", …" if len(index) > limit else "")
