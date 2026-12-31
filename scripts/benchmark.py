"""Mesure la latence et le débit de l'API vus par le client, avec 1, 4 puis 64 appels simultanés.

À lancer sur une base jetable : chaque appel est enregistré.
Usage : API_KEY=... uv run --all-groups python scripts/benchmark.py http://127.0.0.1:8010 resultat.json
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

from credit_scoring.modeling import load_dataset, split
from credit_scoring.simulation import REQUIRED, demande_from_features

ROOT = Path(__file__).resolve().parents[1]
SECONDS = 8


def worker(url: str, payloads: list[bytes], threads: int, start_at: float, seed: int) -> list[tuple[float, int]]:
    """Un processus client ; en répartir plusieurs évite que le client soit lui-même le goulot."""

    def loop(k: int) -> list[tuple[float, int]]:
        rng = np.random.default_rng([seed, k])
        headers = {"X-API-Key": os.environ["API_KEY"], "Content-Type": "application/json"}
        results = []
        with httpx.Client(base_url=url, headers=headers, timeout=30) as client:
            client.get("/health")
            time.sleep(max(0, start_at - time.time()))
            while time.time() < start_at + SECONDS:
                begin = time.perf_counter()
                response = client.post("/predict", content=payloads[rng.integers(len(payloads))])
                results.append(((time.perf_counter() - begin) * 1000, response.status_code))
        return results

    with ThreadPoolExecutor(threads) as pool:
        return [r for part in pool.map(loop, range(threads)) for r in part]


def measure(url: str, payloads: list[bytes], concurrency: int) -> dict:
    processes = min(8, concurrency)
    start_at = time.time() + 3
    with ProcessPoolExecutor(processes) as pool:
        futures = [
            pool.submit(worker, url, payloads, concurrency // processes, start_at, seed) for seed in range(processes)
        ]
        results = [r for f in futures for r in f.result()]
    ms = np.array([r[0] for r in results])
    return {
        "appels_simultanes": concurrency,
        "appels": len(ms),
        "erreurs": sum(r[1] != 200 for r in results),
        "debit_par_s": round(len(ms) / SECONDS, 1),
        "mediane_ms": round(float(np.median(ms)), 1),
        "p95_ms": round(float(np.percentile(ms, 95)), 1),
        "p99_ms": round(float(np.percentile(ms, 99)), 1),
    }


def main(url: str, out: Path) -> None:
    X = split(*load_dataset(ROOT / "data/processed/features.parquet"))[1].head(5000).dropna(subset=REQUIRED)
    payloads = [json.dumps(demande_from_features(int(i), r)).encode() for i, r in X.head(2000).iterrows()]
    results = []
    for concurrency in (1, 4, 64):
        results.append(measure(url, payloads, concurrency))
        print(results[-1], flush=True)
    out.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
