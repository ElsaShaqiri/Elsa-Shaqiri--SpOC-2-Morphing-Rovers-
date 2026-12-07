"""Compare two solutions scenario by scenario with the official simulator.

Usage:
    python benchmarks/compare_solutions.py                          # stage 3 against stage 4
    python benchmarks/compare_solutions.py results/solution.npy results/solution_final.npy
    python benchmarks/compare_solutions.py before.npy after.npy

Writes results/scenario_comparison.md and .png for stage 3 against stage 4; any other pair adds the name
of the second solution, e.g. solution_final.npy -> results/scenario_comparison_final.md and .png.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rovers.official import ROOT, load, scenarios  # noqa: E402

RESULTS = ROOT / "results"
NAMES = {"solution": "Stage 3", "solution_cmaes": "Stage 4", "solution_offsets": "Stage 5",
         "solution_cycle": "Stage 6", "solution_legs": "Stage 7", "solution_final": "Final"}


def evaluate(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Official score and final distance d/d0 (0 = sample reached) of every scenario."""
    mod = load()
    rows = []
    for map_id, scenario_id in scenarios():
        distance, time = mod.udp.run_single_scenario(mod.Rover(np.asarray(x, dtype=float)), map_id, scenario_id)
        rows.append((float((1 + distance) * time), float(distance)))
    scores, distances = np.array(rows).T
    return scores, distances


def markdown(names: list[str], before, after) -> str:
    (s0, d0), (s1, d1) = before, after
    delta = s1 - s0
    lines = [
        f"| | {names[0]} | {names[1]} |",
        "|---|---|---|",
        f"| fitness (mean of 30 scenarios) | {s0.mean():.4f} | {s1.mean():.4f} |",
        f"| samples reached | {int((d0 == 0).sum())} / 30 | {int((d1 == 0).sum())} / 30 |",
        f"| best / worst scenario | {s0.min():.3f} / {s0.max():.3f} | {s1.min():.3f} / {s1.max():.3f} |",
        f"| scenarios better / worse than the other | {int((delta > 0).sum())} / {int((delta < 0).sum())} "
        f"| {int((delta < 0).sum())} / {int((delta > 0).sum())} |",
        "",
        f"| Scenario | {names[0]} | {names[1]} | Change |",
        "|---|---|---|---|",
    ]
    for i, (m, s) in enumerate(scenarios()):
        mark0, mark1 = ("" if d == 0 else " (missed)" for d in (d0[i], d1[i]))
        lines.append(f"| map {m + 1}, scenario {s + 1} | {s0[i]:.4f}{mark0} | {s1[i]:.4f}{mark1} "
                     f"| {delta[i]:+.4f} |")
    return "\n".join(lines) + "\n"


def plot(names: list[str], s0: np.ndarray, s1: np.ndarray, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
    better, worse = "#2a78d6", "#eb6834"
    delta = s1 - s0
    order = np.argsort(delta)
    labels = [f"map {m + 1}, sc. {s + 1}" for m, s in scenarios()]

    fig, ax = plt.subplots(figsize=(9, 6.4), dpi=150, facecolor=surface)
    ax.set_facecolor(surface)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.tick_params(colors=ink2, labelsize=8, length=0)
    ax.grid(axis="x", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.barh(range(len(order)), delta[order], height=0.7,
            color=[better if v < 0 else worse for v in delta[order]])
    ax.axvline(0, color=ink2, linewidth=1)
    ax.set_yticks(range(len(order)), [labels[i] for i in order])
    ax.invert_yaxis()
    ax.set_xlabel("change in scenario score (negative = better)", color=ink2, fontsize=9)
    ax.set_title(f"{names[1]} against {names[0]}: mean {s0.mean():.3f} to {s1.mean():.3f}",
                 color=ink, fontsize=12, loc="left", pad=12)
    fig.tight_layout()
    fig.savefig(path, facecolor=surface)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("before", nargs="?", type=Path, default=RESULTS / "solution.npy")
    parser.add_argument("after", nargs="?", type=Path, default=RESULTS / "solution_cmaes.npy")
    args = parser.parse_args()
    names = [NAMES.get(p.stem, p.stem) for p in (args.before, args.after)]
    stem = args.after.stem
    suffix = stem[len("solution_"):] if stem.startswith("solution_") else stem
    default = (args.before.stem, stem) == ("solution", "solution_cmaes")
    out = "scenario_comparison" + ("" if default else f"_{suffix}")
    results = [evaluate(np.load(p)) for p in (args.before, args.after)]
    text = markdown(names, *results)
    (RESULTS / f"{out}.md").write_text(text, encoding="utf-8")
    plot(names, results[0][0], results[1][0], RESULTS / f"{out}.png")
    print(text)


if __name__ == "__main__":
    main()
