"""Simule 14 jours de production en appelant la vraie API, puis répartit les appels sur les jours passés.

Scores, erreurs et latences sont ceux que l'API a réellement produits ; seules les dates sont réécrites.
- Jours 1 à 7 : clients habituels.
- Jours 8 à 14 : un nouveau partenaire monte en charge (30 % à 60 % des appels), avec des clients de moins de 35 ans.
- Jour 10 : le partenaire envoie l'âge en texte dans une partie des appels (erreurs 422).
- Jour 12 : pic de charge, 64 appels simultanés au lieu de 4 (latence).

Usage : DATABASE_URL=... API_KEY=... uv run --all-groups python scripts/simulate_traffic.py [dernier jour AAAA-MM-JJ]
"""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import psycopg

from credit_scoring.modeling import load_dataset, split
from credit_scoring.simulation import REQUIRED, demande_from_features, new_partner

ROOT = Path(__file__).resolve().parents[1]
API_URL = os.environ.get("API_URL", "http://127.0.0.1:8010")
DAYS, PER_DAY = 14, 350
DRIFT_DAY, ERROR_DAY, LOAD_DAY = 8, 10, 12


def day_requests(day: int, usual: list[dict], young: list[dict], rng: np.random.Generator) -> list[dict]:
    share = 0.0 if day < DRIFT_DAY else 0.30 + 0.05 * (day - DRIFT_DAY)
    requests = []
    for _ in range(rng.poisson(PER_DAY)):
        partner = rng.random() < share
        demande = new_partner(young[rng.integers(len(young))]) if partner else usual[rng.integers(len(usual))]
        if partner and day == ERROR_DAY and rng.random() < 0.5:
            demande = demande | {"age": str(round(demande["age"]))}
        elif rng.random() < 0.01:  # fautes de saisie ordinaires
            demande = demande | {"age": -1}
        requests.append(demande)
    return requests


def main(last_day: date) -> None:
    rng = np.random.default_rng(42)
    X = split(*load_dataset(ROOT / "data/processed/features.parquet"))[1].head(5000).dropna(subset=REQUIRED)
    usual = [demande_from_features(int(i), r) for i, r in X.iterrows()]
    young = [d for d in usual if d["age"] < 35]
    sent = []
    with httpx.Client(
        base_url=API_URL, headers={"X-API-Key": os.environ["API_KEY"]}, timeout=30,
        limits=httpx.Limits(max_connections=64, max_keepalive_connections=64),
    ) as client:  # fmt: skip
        for day in range(1, DAYS + 1):
            requests = day_requests(day, usual, young, rng)
            with ThreadPoolExecutor(64 if day == LOAD_DAY else 4) as pool:
                responses = list(pool.map(lambda d: client.post("/predict", json=d), requests))
            midnight = datetime.combine(last_day - timedelta(days=DAYS - day), datetime.min.time(), UTC)
            hours = np.sort(rng.uniform(7, 19, len(responses)))  # heures d'ouverture
            sent += [
                (midnight + timedelta(hours=float(h)), r.headers["X-Request-ID"])
                for h, r in zip(hours, responses, strict=True)
            ]
            errors = sum(r.status_code >= 400 for r in responses)
            print(f"jour {day:2d} : {len(responses)} appels, {errors} erreurs", flush=True)
    time.sleep(2)  # l'API écrit en base juste après avoir répondu
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn, conn.cursor() as cur:
        cur.executemany("UPDATE predictions SET created_at = %s WHERE request_id = %s", sent)
        if cur.rowcount != len(sent):
            raise SystemExit(f"{cur.rowcount} appels retrouvés en base sur {len(sent)} : simulation annulée")
    print(f"{len(sent)} appels enregistrés")


if __name__ == "__main__":
    main(date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date.today() - timedelta(days=1))
