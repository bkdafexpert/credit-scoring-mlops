#!/usr/bin/env bash
# Vérifie qu'une API démarrée répond.  Usage : scripts/smoke_test.sh http://localhost:8000
# Avec API_KEY défini, vérifie aussi la clé et un score. Ne pas le faire en production : ces appels seraient journalisés.
set -euo pipefail
url=${1%/}

health=$(curl -fsS --retry 30 --retry-delay 2 --retry-all-errors --max-time 10 "$url/health")
echo "$health"
grep -q '"statut":"ok"' <<<"$health"
if [[ -n "${EXPECT_DATABASE:-}" ]]; then grep -q '"base_de_donnees":"ok"' <<<"$health"; fi
[[ -n "${API_KEY:-}" ]] || exit 0

demande='{"genre":"F","age":42,"anciennete_emploi":8.5,"revenu_annuel":180000,"montant_credit":450000,"annuite":24000,
"prix_bien":400000,"nb_enfants":1,"nb_personnes_foyer":3,"niveau_etudes":"superieur","score_externe_2":0.62}'
predict() { curl -sS --max-time 10 -H 'Content-Type: application/json' -d "$demande" "$@" "$url/predict"; }

code=$(predict -o /dev/null -w '%{http_code}')
[[ "$code" == 401 ]] || { echo "sans clé, 401 attendu, reçu $code"; exit 1; }
score=$(predict -f -H "X-API-Key: $API_KEY")
echo "$score"
grep -qE '"decision":"(accordé|refusé)"' <<<"$score"
