"""Stage 2 seeding: k-means++ against uniform random initial forms, 10 seeds each.

Both variants run the same Lloyd iterations (k = 4, windows of 10 patches, as in solve.py) on the
real terrain patches; only the initial forms differ:

  * k-means++  the first form is a random patch, each next one is a patch sampled with probability
               proportional to (1 / max_i V(F_i, T) - 1)^2, its squared extra time (rovers/masks.py)
  * uniform    4 patches chosen uniformly at random

Reported: the model cost J after seeding and after Lloyd (lower is better, 1.0 = top speed
everywhere), and the number of iterations. One restart per seed, so the spread is visible.

Usage:  python benchmarks/seeding.py          (about 4 minutes)
Writes results/seeding.md.
"""
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rovers.masks as masks  # noqa: E402
from rovers.official import ROOT  # noqa: E402
from rovers.terrain import sample_all  # noqa: E402

RESULTS = ROOT / "results"
SEEDS = range(10)
KMEANS_PP = masks._kmeans_pp


def uniform_seeding(patches: torch.Tensor, k: int, rng: np.random.Generator) -> torch.Tensor:
    return patches[rng.choice(len(patches), size=k, replace=False)].clone()


def run(patches: torch.Tensor, window: torch.Tensor, seeding, seed: int) -> tuple[float, float, int, float]:
    """(J after seeding, J after Lloyd, iterations, seconds) for one seed."""
    masks._kmeans_pp = seeding  # lloyd() looks the seeding function up at call time
    try:
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        result = masks.lloyd(patches, 4, np.random.default_rng(seed), window=window)
        return result.history[0], result.cost, result.iterations, time.perf_counter() - t0
    finally:
        masks._kmeans_pp = KMEANS_PP


def summary_row(name: str, rows: list[tuple[float, float, int, float]]) -> str:
    start = [r[0] for r in rows]
    final = [r[1] for r in rows]
    return (f"| {name} | {statistics.mean(start):.4f} | {statistics.mean(final):.4f} | {min(final):.4f} | "
            f"{max(final):.4f} | {statistics.pstdev(final):.4f} | {statistics.mean(r[2] for r in rows):.1f} | "
            f"{statistics.mean(r[3] for r in rows):.1f} s |")


def table(results: dict[str, list]) -> str:
    lines = ["| Seeding | J after seeding (mean) | J after Lloyd (mean) | best | worst | std | iterations | time |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [summary_row(name, rows) for name, rows in results.items()]
    pp, uni = ([r[1] for r in rows] for rows in results.values())
    wins = sum(a < b for a, b in zip(pp, uni, strict=True))
    lines += ["", f"{len(pp)} seeds each, one restart per seed, k = 4, windows of 10 patches, "
              f"{len(pp)} vs {len(uni)} runs on the same 8 262 patches. With the same seed, k-means++ ends "
              f"lower in {wins} of {len(pp)} cases."]
    return "\n".join(lines) + "\n"


def main() -> None:
    print("sampling the terrain patches ...", flush=True)
    patches, owner = sample_all()
    data = torch.as_tensor(patches, dtype=torch.float32)
    window = torch.as_tensor(masks.make_windows(owner, 10))
    results: dict[str, list] = {"k-means++": [], "uniform": []}
    for seed in SEEDS:
        for name, seeding in (("k-means++", KMEANS_PP), ("uniform", uniform_seeding)):
            results[name].append(run(data, window, seeding, seed))
            print(f"seed {seed} {name:9s}: J {results[name][-1][0]:.4f} -> {results[name][-1][1]:.4f}", flush=True)
    text = table(results)
    (RESULTS / "seeding.md").write_text(text, encoding="utf-8")
    print(text)
    print("Saved results/seeding.md")


if __name__ == "__main__":
    main()
