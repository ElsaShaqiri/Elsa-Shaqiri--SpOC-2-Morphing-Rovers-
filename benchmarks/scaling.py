"""How the time of one Lloyd iteration (stage 2) grows with the number of terrain patches n.

docs/algorithm.md gives O(n k d) for the assignment and O(150 n d) for the update, so for large n
the time should grow linearly: slope 1 on a log-log plot. This measures it on the real patches
(8 262 along the 30 routes, spacing 6 px): random subsets below 8 262, and resampled with
replacement above it, to see where the linear regime starts. k = 4, per-patch assignment.

One iteration is timed as lloyd(max_iter=1) minus lloyd(max_iter=0) (the k-means++ seeding alone),
with the same seed; best of 3.

Usage:  python benchmarks/scaling.py          (about 3 minutes)
Writes results/scaling.md and results/scaling.png.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rovers.masks import lloyd  # noqa: E402
from rovers.official import ROOT  # noqa: E402
from rovers.terrain import sample_all  # noqa: E402

RESULTS = ROOT / "results"
SIZES = (1000, 2000, 4000, 8262, 32000, 128000, 512000)
LARGE = 3  # the slope of the linear regime is fitted on the largest sizes
REPEATS = 3


def timed(patches: torch.Tensor, iterations: int, seed: int) -> float:
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    lloyd(patches, 4, np.random.default_rng(seed), max_iter=iterations, tol=-1)
    return time.perf_counter() - t0


def one_iteration(patches: torch.Tensor, seed: int) -> float:
    return min(timed(patches, 1, seed) - timed(patches, 0, seed) for _ in range(REPEATS))


def slope(sizes, seconds) -> float:
    return float(np.polyfit(np.log(sizes), np.log(seconds), 1)[0])


def table(sizes, seconds) -> str:
    lines = ["| Patches n | One Lloyd iteration | Time per patch |", "|---|---|---|"]
    for n, t in zip(sizes, seconds, strict=True):
        lines.append(f"| {n} | {t:.2f} s | {1e3 * t / n:.3f} ms |")
    lines += ["", f"Log-log slope over the {LARGE} largest sizes: {slope(sizes[-LARGE:], seconds[-LARGE:]):.2f} "
              f"(1.00 = linear in n); over all sizes: {slope(sizes, seconds):.2f}. "
              f"k = 4 forms, d = 121, 150 update steps per form, best of {REPEATS} runs, "
              f"torch {torch.__version__}, {torch.get_num_threads()} threads."]
    return "\n".join(lines) + "\n"


def plot(sizes, seconds, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(sizes, seconds, "o-", label=f"measured (slope {slope(sizes[-LARGE:], seconds[-LARGE:]):.2f} "
              f"for the largest n)")
    ax.axvline(8262, color="C1", lw=1, ls=":", label="the real problem: 8 262 patches")
    ref = seconds[-1] * np.asarray(sizes) / sizes[-1]
    ax.loglog(sizes, ref, "--", color="grey", label="linear in n (slope 1)")
    ax.set_xlabel("terrain patches n")
    ax.set_ylabel("seconds per Lloyd iteration")
    ax.set_title("Stage 2: time of one Lloyd iteration against n")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> None:
    print("sampling the terrain patches ...", flush=True)
    patches, _ = sample_all()
    data = torch.as_tensor(patches, dtype=torch.float32)
    rng = np.random.default_rng(0)
    seconds = []
    for n in SIZES:
        subset = data[np.sort(rng.choice(len(data), size=n, replace=n > len(data)))]
        seconds.append(one_iteration(subset, seed=1))
        print(f"n = {n:5d}: {seconds[-1]:.2f} s", flush=True)
    text = table(SIZES, seconds)
    (RESULTS / "scaling.md").write_text(text, encoding="utf-8")
    plot(SIZES, seconds, RESULTS / "scaling.png")
    print(text)
    print("Saved results/scaling.md and results/scaling.png")


if __name__ == "__main__":
    main()
