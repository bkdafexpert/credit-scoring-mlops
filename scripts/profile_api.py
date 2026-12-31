"""Profile (cProfile) le traitement d'une demande par la route `/predict`, hors réseau et hors base.

Usage : uv run --all-groups python scripts/profile_api.py reports/optimisation/profil_avant.txt
"""

import cProfile
import io
import pstats
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from credit_scoring.api.app import LOGGED_PATH, create_app
from credit_scoring.api.config import Settings
from credit_scoring.api.model import ScoringModel
from credit_scoring.api.schemas import DemandeCredit
from credit_scoring.modeling import load_dataset, split
from credit_scoring.simulation import REQUIRED, demande_from_features

ROOT = Path(__file__).resolve().parents[1]
N = 500


def main(out: Path) -> None:
    X = split(*load_dataset(ROOT / "data/processed/features.parquet"))[1].dropna(subset=REQUIRED).head(N)
    demandes = [DemandeCredit(**demande_from_features(int(i), r)) for i, r in X.iterrows()]
    histories = {int(i): {k: v for k, v in r.items() if v == v} for i, r in X.iterrows()}
    app = create_app(Settings(_env_file=None, app_env="test", model_dir=ROOT / "models"))
    app.state.model = ScoringModel.load(ROOT / "models")
    app.state.storage = SimpleNamespace(client_history=histories.get)
    predict = next(r.endpoint for r in app.routes if r.path == LOGGED_PATH)

    def call(demande: DemandeCredit) -> None:
        predict(demande, SimpleNamespace(app=app, state=SimpleNamespace(record={"request_id": "profil"})))

    for d in demandes[:50]:
        call(d)
    times = []
    for d in demandes:
        start = time.perf_counter()
        call(d)
        times.append((time.perf_counter() - start) * 1000)
    profiler = cProfile.Profile()
    for d in demandes:
        profiler.runcall(call, d)

    buffer = io.StringIO()
    pstats.Stats(profiler, stream=buffer).sort_stats("cumulative").print_stats(25)
    text = re.sub(r"\S*/(?:site-packages|src|lib/python[\d.]+)/", "", buffer.getvalue())
    header = (
        f"Traitement d'une demande, sans profileur : médiane {np.median(times):.3f} ms, "
        f"p95 {np.percentile(times, 95):.3f} ms ({N} demandes)\n"
        "Le détail ci-dessous est mesuré avec cProfile, qui ralentit l'exécution : "
        "lire les proportions, pas les durées.\n"
    )
    out.write_text(header + "\n".join(line.rstrip() for line in text.splitlines()) + "\n")
    print(header)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
