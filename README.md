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

L'API FastAPI sert le modèle champion, exporté dans `models/` sans dépendance à MLflow, puis converti en ONNX.

```bash
cp .env.example .env                 # puis renseigner API_KEY et POSTGRES_PASSWORD
docker compose up --build -d         # API : http://localhost:8010/docs
docker compose --profile test run --build --rm tests
```

| Route | Rôle |
|---|---|
| `POST /predict` | probabilité de défaut et décision (en-tête `X-API-Key` obligatoire) |
| `GET /health` | commit en service, état du modèle et de la base |

- **Entrées** : 10 champs obligatoires et 5 facultatifs ; l'API calcule les ratios. Les autres variables viennent
  de l'historique du client si `client_id` est connu, sinon elles sont absentes (LightGBM accepte les valeurs manquantes).
- **Erreurs** : 401 (clé), 422 (donnée absente, hors plage, incohérente ou de mauvais type), 503 (historique indisponible).
- **Journal** : chaque appel à `/predict` est enregistré dans la table PostgreSQL `predictions` (entrées, score, temps,
  erreur). Si la base tombe, l'API continue de répondre et écrit l'erreur dans ses journaux JSON.

Charger l'historique de 5 000 clients du jeu de test (données locales, non versionnées) :

```bash
set -a; . ./.env; set +a; uv run --all-groups python scripts/load_clients.py 5000
```

## Suivi en production

![Tableau de bord](reports/screenshots/tableau_de_bord.png)

| Outil | Adresse | Rôle |
|---|---|---|
| Tableau de bord (Grafana) | http://127.0.0.1:8513 | erreurs, latence, refus, dérive, seuils |
| Analyse détaillée (Streamlit) | http://127.0.0.1:8511 | temps de calcul, scores, dérive par variable, anomalies en clair |
| pgweb, en lecture seule | http://localhost:8512 | consulter la base (`docker compose --profile admin up -d`) |
| [notebook 05](notebooks/05_derive_donnees.ipynb) | | analyse complète de la dérive, avec Evidently |

Grafana lit PostgreSQL avec un compte en lecture seule, sans accès aux données des clients. Définir `GRAFANA_DB_PASSWORD`
dans `.env`, puis lancer `scripts/setup_grafana.py` avant le premier démarrage et chaque jour pour actualiser la dérive.

**Lire les indicateurs**

| Indicateur | Alerte si | Que faire |
|---|---|---|
| Appels en erreur | plus de 5 % par jour | lire la colonne `error` : 422 = données mal envoyées, 5xx = panne de l'API ou de la base |
| Latence p95 | plus de 100 ms | comparer au temps de calcul du modèle : s'il est stable, les requêtes attendent leur tour |
| Taux de refus | plus de 10 points d'écart avec la référence (31 %) | chercher quels clients ont changé |
| PSI d'une variable | plus de 0,25 (à surveiller dès 0,10) | vérifier d'abord la part de valeurs manquantes, puis la population |

- **Référence** (`models/reference.json`, créée par `scripts/build_reference.py`) : variables du jeu d'entraînement et
  scores de 20 000 clients du jeu de test, résumés par tranches. Aucune donnée individuelle.
- **Une dérive n'est pas une erreur du modèle** : elle signale qu'il faut vérifier. La performance réelle ne se mesure
  qu'une fois les remboursements connus.
- **Evidently** ne gère pas pandas 3 : il tourne dans un environnement isolé (`monitoring/evidently_report.py`).

**Trafic de démonstration** : `scripts/simulate_traffic.py` appelle la vraie API avec des clients du jeu de test, puis
répartit les appels sur 14 jours. Il provoque une dérive, une série d'erreurs et un pic de charge.

```bash
set -a; . ./.env; set +a; uv run --all-groups python scripts/simulate_traffic.py
```

**Données personnelles (RGPD)** : le tableau de bord ne lit ni l'identifiant du client ni sa demande. Les valeurs refusées
et la clé d'API ne sont jamais enregistrées. La durée de conservation est à fixer avec le métier ; par exemple, pour
supprimer les appels de plus de 12 mois :

```bash
docker compose exec db psql -U scoring -c "DELETE FROM predictions WHERE created_at < now() - interval '12 months'"
```

## CI/CD

[`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml) enchaîne trois étapes ; un échec arrête la suite.

| Étape | Quand | Contenu |
|---|---|---|
| Tests | push sur `main` ou `dev`, pull request | Ruff, puis Pytest avec un vrai PostgreSQL |
| Image Docker | si les tests passent | construction, démarrage avec 512 Mo, refus sans clé (401), demande d'un score |
| Déploiement | push sur `main` seulement | `railway up`, puis contrôle que `/health` renvoie le nouveau commit et une base accessible |

**Mise en place sur Railway** (une fois) :

1. Créer un projet avec une base PostgreSQL (service `Postgres`) et un service vide `api`.
2. Dans les variables du service `api` : `API_KEY` et `DATABASE_URL` = `${{Postgres.DATABASE_URL}}`.
3. Dans ses réglages : générer un domaine public et indiquer `/health` comme chemin de contrôle (healthcheck).
4. Créer un jeton de projet (*project token*) pour l'environnement de production.
5. Sur GitHub, *Settings → Secrets and variables → Actions* : secret `RAILWAY_TOKEN` ; variables `RAILWAY_SERVICE` (`api`)
   et `API_URL` (adresse publique). Sans `RAILWAY_SERVICE`, l'étape de déploiement est ignorée.

La clé d'API et l'adresse de la base restent chez Railway ; GitHub ne détient que le jeton de déploiement.
**Revenir en arrière** : redéployer la version précédente depuis Railway, ou annuler le commit avec `git revert`.

## Performance

Le profilage a montré que pandas prenait l'essentiel du temps, pas le modèle. L'API utilise donc NumPy et ONNX Runtime :

| | Avant | Après |
|---|---|---|
| Latence p95, 4 appels simultanés | 25,6 ms | **8,5 ms** |
| Débit, 64 appels simultanés | 203 /s | **588 /s** |
| Image Docker | 764 Mo | **468 Mo** |
| Décisions différentes (61 502 clients) | | **0** |

Méthode, comparaisons et limites : [rapport d'optimisation](reports/optimisation/rapport.md).

Si le modèle change, régénérer sa version ONNX : `uv run --all-groups python scripts/export_onnx.py`.

## Organisation

| Fichier | Contenu |
|---|---|
| `notebooks/01_preparation_donnees.ipynb` | exploration, jointure des 7 tables, feature engineering (766 variables) |
| `notebooks/02_comparaison_modeles.ipynb` | score métier, 5 modèles en validation croisée, suivi MLflow |
| `notebooks/03_optimisation_registry.ipynb` | recherche d'hyperparamètres, seuil métier, test, model registry |
| `notebooks/04_interpretabilite_shap.ipynb` | importance globale et locale (SHAP) |
| `notebooks/05_derive_donnees.ipynb` | dérive des données et anomalies en production |
| `src/credit_scoring/features.py` | jointures et agrégations (adapté du kernel Kaggle de jsaguiar) |
| `src/credit_scoring/metrics.py` | coût métier, optimisation du seuil, scorer scikit-learn |
| `src/credit_scoring/modeling.py` | chargement, découpage, validation croisée |
| `src/credit_scoring/tracking.py` | aides MLflow |
| `src/credit_scoring/serving.py` | modèle pyfunc qui embarque le seuil et renvoie la décision |
| `src/credit_scoring/api/` | API : configuration, validation, variables, modèle, stockage |
| `src/credit_scoring/monitoring.py` | PSI, indicateurs par jour, alertes |
| `src/credit_scoring/simulation.py` | demandes simulées à partir du jeu de test |
| `monitoring/` | tableaux de bord Grafana et Streamlit, rapport Evidently |
| `.github/workflows/` | pipeline CI/CD |
| `models/` | modèle d'origine et version ONNX, métadonnées (seuil, variables) et référence du suivi |
| `scripts/` | construction des features, exports du modèle, trafic simulé, profilage et test de charge |
| `reports/` | rapport d'optimisation, figures, captures (MLflow, stockage, tableau de bord), rapport Evidently, sortie du test de serving |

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
