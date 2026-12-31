#!/usr/bin/env bash
# Vérifie qu'une API démarrée répond.  Usage : scripts/smoke_test.sh http://localhost:8000
# Avec EXPECT_COMMIT, attend que ce commit soit en ligne ; avec EXPECT_DATABASE, exige une base accessible.
# Avec API_KEY défini, vérifie aussi la clé et un score. Ne pas le faire en production : ces appels seraient journalisés.
set -euo pipefail
url=${1%/}

for _ in $(seq "${TRIES:-60}"); do
  health=$(curl -fsS --max-time 10 "$url/health" 2>/dev/null || true)
  if [[ -n "$health" && "$health" == *"\"commit\":\"${EXPECT_COMMIT:-}"* ]]; then break; fi
  sleep 2
done
echo "${health:-aucune réponse de $url/health}"
if [[ "$health" != *"\"commit\":\"${EXPECT_COMMIT:-}"* ]]; then echo "commit attendu : ${EXPECT_COMMIT:-tous}"; exit 1; fi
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
