# /// script
# requires-python = "==3.13.*"
# dependencies = ["evidently==0.7.23", "pandas>=2.3,<3", "pyarrow"]
# ///
"""Compare production et référence avec Evidently, dans un environnement isolé (Evidently ne gère pas pandas 3).

Usage : uv run --script monitoring/evidently_report.py reference.parquet production.parquet sortie.html sortie.json
"""

import json
import sys

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset


def main(reference: str, production: str, html: str, summary: str) -> None:
    ref, prod = pd.read_parquet(reference), pd.read_parquet(production)
    categorical = [c for c in ref if ref[c].nunique() <= 2]
    definition = DataDefinition(
        numerical_columns=[c for c in ref if c not in categorical], categorical_columns=categorical
    )
    # Méthodes par défaut au-delà de 1 000 lignes : Wasserstein normalisée (nombres), Jensen-Shannon (catégories)
    result = Report([DataDriftPreset()]).run(
        Dataset.from_pandas(prod, definition), Dataset.from_pandas(ref, definition)
    )
    result.save_html(html)
    rows = [
        {
            "variable": m["config"]["column"],
            "methode": m["config"]["method"],
            "seuil": m["config"]["threshold"],
            "valeur": float(m["value"]),
        }
        for m in result.dict()["metrics"]
        if m["config"]["type"].endswith("ValueDrift")
    ]
    with open(summary, "w") as file:
        json.dump(rows, file, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
