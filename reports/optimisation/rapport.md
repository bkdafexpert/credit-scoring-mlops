# Optimisation de l'API : avant / après

**Résultat** : une demande est traitée 25 fois plus vite dans le code de l'API (3,1 → 0,12 ms). Vu du client, réseau et
base compris, la latence est divisée par 2,5 à 3 et le débit presque multiplié par 3. Les décisions sont identiques.

![Latence avant et après](../figures/06_latence_avant_apres.png)

## 1. Ce que montre le profilage

cProfile sur 500 demandes de vrais clients du jeu de test ([avant](profil_avant.txt), [après](profil_apres.txt)) :

| Étape, version de départ | Part du temps |
|---|---|
| Construire la ligne de 766 variables avec pandas | 58 % |
| Calculer le score avec scikit-learn et LightGBM, qui relisent ce tableau pandas | 37 % |

Le calcul des 942 arbres prend environ 0,1 ms. Presque tout le reste du temps servait à fabriquer et à vérifier un tableau
pandas pour **un seul** client.

## 2. Solutions comparées

Temps médian du calcul du score seul, pour un client :

| Solution | Temps | Choix |
|---|---|---|
| LightGBM avec pandas (départ) | 1,44 ms | |
| LightGBM avec NumPy, 1 fil | 0,10 ms | l'essentiel du gain, mais garde LightGBM et scikit-learn dans l'image |
| **ONNX Runtime avec NumPy, 1 fil** | **0,05 ms** | **retenu** : le plus rapide, et l'API n'a plus besoin de pandas, scikit-learn ni LightGBM |
| Quantification | non testée | celle d'ONNX Runtime vise les réseaux de neurones, pas les arbres de décision |

## 3. Mesures avant / après

`scripts/benchmark.py` : 8 s par niveau de charge, vraies demandes avec historique, PostgreSQL. Même machine (Mac, 18 cœurs),
conteneur limité à 2 processeurs et 1 Go.

| Appels simultanés | Médiane | p95 | Débit |
|---|---|---|---|
| 1 | 4,6 → **1,8 ms** | 5,5 → **2,1 ms** | 213 → **538 /s** |
| 4 | 18,6 → **6,0 ms** | 25,6 → **8,5 ms** | 211 → **650 /s** |
| 64 | 317 → **108 ms** | 366 → **123 ms** | 203 → **588 /s** |

| Ressource | Avant | Après |
|---|---|---|
| Image Docker | 764 Mo | 468 Mo |
| Mémoire après le test de charge | 193 Mo | 140 Mo |

Aucune erreur pendant les tests. La mesure « avant » a été refaite à la fin : résultats équivalents.

## 4. Pas de régression

| 61 502 clients du jeu de test | LightGBM | ONNX |
|---|---|---|
| AUC | 0,7906 | 0,7906 |
| Coût métier | 0,4829 | 0,4829 |
| Décisions différentes | | **0** |

L'écart de score maximal est de 0,0000006 (ONNX calcule en 32 bits). `tests/api/test_parity.py` le vérifie. Un des tests
se passe des données clients : il pourra donc tourner dans la CI.

## 5. Configuration retenue

| Réglage | Choix | Raison |
|---|---|---|
| Fils de calcul ONNX | 1 | un seul client par calcul ; évite que les requêtes simultanées se disputent le processeur |
| Processus uvicorn | 1 | avec 2 : [même débit](charge_2_processus.json), mais 309 Mo de mémoire au lieu de 144 (mesuré avant l'ajout d'uvloop) |
| Serveur web | `uvloop` et `httptools` | +11 % de débit à 64 appels simultanés |
| Matériel | processeur, sans GPU | le calcul du score ne prend que 0,05 ms |

## 6. Limites

- À 64 appels simultanés, le p95 (123 ms) dépasse encore le seuil d'alerte de 100 ms du suivi.
- Le modèle n'est plus le goulot : une demande refusée (422), sans calcul de score, coûte presque autant. Le temps restant
  vient du serveur web, de la validation et de la base. Pour aller plus loin, il faudrait plus de processeurs ou plusieurs
  conteneurs.
- Mesures faites en local : elles seront différentes sur l'hébergeur.

## Reproduire

```bash
uv run --all-groups python scripts/export_onnx.py
uv run --all-groups python scripts/profile_api.py reports/optimisation/profil_apres.txt
API_KEY=... uv run --all-groups python scripts/benchmark.py http://127.0.0.1:8010 resultat.json   # base jetable
```
