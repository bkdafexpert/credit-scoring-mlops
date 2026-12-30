# Scoring crédit — Prêt à dépenser

Projet OpenClassrooms « Initiez-vous au MLOps (partie 1/2) », option B.

Modèle de scoring qui prédit la probabilité de défaut d'un client à partir des données
[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/data), avec un suivi MLOps
de bout en bout sous MLflow : tracking des expériences, model registry et serving.

## Résultats

Le modèle retenu est LightGBM avec `class_weight="balanced"`, hyperparamètres optimisés par `RandomizedSearchCV` sur le score métier.

| Jeu de test (61 502 clients) | Coût métier ↓ | AUC | Accuracy |
|---|---|---|---|
| Seuil optimisé **0,46** | **0,483** | 0,791 | 0,725 |
| Seuil par défaut 0,5 | 0,485 | 0,791 | 0,760 |
| Modèle naïf (tout accorder) | 0,807 | 0,5 | 0,919 |

Coût métier : `(10 × FN + 1 × FP) / n`, car un faux négatif (crédit accordé à un client qui fera défaut) coûte 10 fois
plus qu'un faux positif (crédit refusé à un bon client). L'AUC de test (0,791) est proche de celle de validation
croisée (0,788) et reste sous 0,82 : rien n'indique de fuite de données.

## API de scoring (partie 2)

L'API FastAPI sert le modèle champion, exporté dans `models/` sans dépendance à MLflow.

```bash
cp .env.example .env                 # puis renseigner API_KEY et POSTGRES_PASSWORD
docker compose up --build -d         # API : http://localhost:8010/docs
docker compose --profile test run --build --rm tests
```

| Route | Rôle |
|---|---|
| `POST /predict` | probabilité de défaut et décision (en-tête `X-API-Key` obligatoire) |
| `GET /health` | état du modèle et de la base |

- **Entrées** : 10 champs obligatoires et 5 facultatifs ; l'API calcule les ratios. Les autres variables viennent
  de l'historique du client si `client_id` est connu, sinon elles sont absentes (LightGBM accepte les valeurs manquantes).
- **Erreurs** : 401 (clé), 422 (donnée absente, hors plage, incohérente ou de mauvais type), 503 (historique indisponible).
- **Journal** : chaque appel à `/predict` est enregistré dans la table PostgreSQL `predictions` (entrées, score, temps,
  erreur). Si la base tombe, l'API continue de répondre et écrit l'erreur dans ses journaux JSON.

Charger l'historique de 5 000 clients du jeu de test (données locales, non versionnées) :

```bash
set -a; . ./.env; set +a; uv run --all-groups python scripts/load_clients.py 5000
```

## Organisation

| Fichier | Contenu |
|---|---|
| `notebooks/01_preparation_donnees.ipynb` | exploration, jointure des 7 tables, feature engineering (766 variables) |
| `notebooks/02_comparaison_modeles.ipynb` | score métier, 5 modèles en validation croisée, suivi MLflow |
| `notebooks/03_optimisation_registry.ipynb` | recherche d'hyperparamètres, seuil métier, test, model registry |
| `notebooks/04_interpretabilite_shap.ipynb` | importance globale et locale (SHAP) |
| `src/credit_scoring/features.py` | jointures et agrégations (adapté du kernel Kaggle de jsaguiar) |
| `src/credit_scoring/metrics.py` | coût métier, optimisation du seuil, scorer scikit-learn |
| `src/credit_scoring/modeling.py` | chargement, découpage, validation croisée |
| `src/credit_scoring/tracking.py` | aides MLflow |
| `src/credit_scoring/serving.py` | modèle pyfunc qui embarque le seuil et renvoie la décision |
| `src/credit_scoring/api/` | API : configuration, validation, variables, modèle, stockage |
| `models/` | modèle exporté et métadonnées (seuil, variables) |
| `scripts/` | construction des features, serveur MLflow, test du serving |
| `reports/` | figures, captures de l'interface MLflow, sortie du test de serving |

## Reproduire

```bash
uv sync --all-groups
```

Les données (zip de 722 Mo fourni dans l'énoncé OpenClassrooms, 2,5 Go une fois décompressé) se placent dans `data/raw/`, qui est exclu de git.

```bash
scripts/mlflow_server.sh            # serveur MLflow : http://127.0.0.1:5050 (SQLite + mlartifacts/)
```

Ensuite, exécuter les notebooks 01 à 04 dans l'ordre (`uv run jupyter lab`).

## Serving du modèle

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5050 uv run mlflow models serve \
  -m "models:/credit-scoring@champion" --env-manager local -p 5001
```

```bash
uv run python scripts/test_serving.py 10
```

La requête `POST /invocations` reçoit des clients au format `dataframe_split` et renvoie pour chacun
`proba_defaut`, `prediction` (1 = défaut), `decision` (« accordé » / « refusé ») et `seuil`.
Voir [reports/test_serving.txt](reports/test_serving.txt).
