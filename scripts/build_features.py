"""Construit data/processed/features.parquet à partir des CSV de data/raw/."""

import time
from pathlib import Path

from credit_scoring.features import TARGET, build_features

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    start = time.perf_counter()
    df = build_features(ROOT / "data" / "raw")
    out = ROOT / "data" / "processed" / "features.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"{df.shape[0]} clients x {df.shape[1]} colonnes -> {out} ({time.perf_counter() - start:.0f} s)")
    print(f"Taux de défaut : {df[TARGET].mean():.2%}")


if __name__ == "__main__":
    main()
