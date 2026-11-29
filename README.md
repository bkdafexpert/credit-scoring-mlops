# Scoring crédit — Prêt à dépenser

Projet OpenClassrooms « Initiez-vous au MLOps (partie 1/2) », option B.

Modèle de scoring qui prédit la probabilité de défaut d'un client à partir des données
[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/data), avec un suivi MLOps
de bout en bout sous MLflow (tracking, model registry, serving).

## Installation

```bash
uv sync --all-groups
```

Les données (2,5 Go) vont dans `data/raw/` (exclu de git) : zip fourni par OpenClassrooms dans l'énoncé.
