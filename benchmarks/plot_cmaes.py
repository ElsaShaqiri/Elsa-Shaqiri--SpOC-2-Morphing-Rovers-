"""Stage 4 with different random seeds: best fitness vs. generation.

Reads results/cmaes_seeds/*_summary.json, written by runs with a fixed generation budget:

    python improve.py --generations 100 --seed 1 --out results/cmaes_seeds/solution_seed1.npy
    (the same for seeds 2 and 3)

A generation budget, unlike a time budget, gives every seed the same number of simulator
evaluations however busy the machine is. The main 30-minute run (results/solution_cmaes_summary.json)
is listed in the table for reference.

Usage:  python benchmarks/plot_cmaes.py
Writes results/cmaes_seeds.md and results/cmaes_convergence.png.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rovers.official import ROOT  # noqa: E402

RESULTS = ROOT / "results"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def table(runs: list[dict], main: dict | None) -> str:
    lines = [
        "| Run | Generations | Simulator evaluations | Search time | Fitness, verified with `udp.fitness` "
        "| Morph threshold τ |",
        "|---|---|---|---|---|---|",
    ]
    for r in runs:
        lines.append(f"| seed {r['parameters']['seed']} | {r['generations']} | {r['simulator_evaluations']} "
                     f"| {r['search_seconds'] / 60:.1f} min | {r['fitness']:.4f} | {r['morph_threshold']:.2f} |")
    if main is not None:
        lines.append(f"| main run (seed {main['parameters']['seed']}, 30 min, ADR-002) | {main['generations']} "
                     f"| {main['simulator_evaluations']} | {main['search_seconds'] / 60:.1f} min "
                     f"| {main['fitness']:.4f} | {main['morph_threshold']:.2f} |")
    finals = [r["fitness"] for r in runs]
    start = runs[0]["start_fitness"]
    gains = [start - f for f in finals]
    lines += [
        "",
        f"All runs start from the stage-3 solution ({start:.4f}), population 64, step size 0.3. "
        f"After {runs[0]['generations']} generations the {len(runs)} seeds reach "
        f"{min(finals):.4f}–{max(finals):.4f} (mean {statistics.mean(finals):.4f}); "
        f"the gain over stage 3 is {min(gains):.4f}–{max(gains):.4f}.",
    ]
    return "\n".join(lines) + "\n"


def plot(runs: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, ink2, muted, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
    colours = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a5cd6"]

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150, facecolor=surface)
    ax.set_facecolor(surface)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(grid)
    ax.tick_params(colors=ink2, labelsize=9)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)

    start = runs[0]["start_fitness"]
    ax.axhline(start, color=muted, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(0, start, f" stage 3 (start): {start:.4f}", color=ink2, fontsize=9, va="bottom")

    for colour, r in zip(colours, runs, strict=False):  # more colours than runs
        g = [p[2] for p in r["trace"]] + [r["generations"]]
        f = [p[1] for p in r["trace"]] + [r["trace"][-1][1]]
        ax.step(g, f, where="post", color=colour, linewidth=2, label=f"seed {r['parameters']['seed']}")
        ax.plot([g[-1]], [r["fitness"]], "o", color=colour, markersize=7, markeredgecolor=surface,
                markeredgewidth=2)

    ax.set_xlim(0, runs[0]["generations"] * 1.12)
    # end labels, pushed apart when two runs finish at almost the same fitness
    low, high = ax.get_ylim()
    gap, last = 0.04 * (high - low), -float("inf")
    for r in sorted(runs, key=lambda r: r["fitness"]):
        y = max(r["fitness"], last + gap)
        ax.annotate(f"{r['fitness']:.4f}", (r["generations"], r["fitness"]),
                    xytext=(r["generations"] * 1.015, y), textcoords="data", color=ink, fontsize=9, va="center")
        last = y
    ax.set_xlabel("generation (64 simulator evaluations each)", color=ink2, fontsize=9)
    ax.set_ylabel("best fitness so far (lower is better)", color=ink2, fontsize=9)
    ax.set_title("Stage 4 (sep-CMA-ES) with three random seeds", color=ink, fontsize=12, loc="left", pad=12)
    legend = ax.legend(frameon=False, fontsize=9, loc="upper right")
    for text in legend.get_texts():
        text.set_color(ink)
    fig.tight_layout()
    fig.savefig(path, facecolor=surface)
    plt.close(fig)


def main() -> None:
    runs = [load(p) for p in sorted((RESULTS / "cmaes_seeds").glob("*_summary.json"))]
    if not runs:
        raise SystemExit("No runs in results/cmaes_seeds/ - see the usage at the top of this file.")
    runs.sort(key=lambda r: r["parameters"]["seed"])
    main_path = RESULTS / "solution_cmaes_summary.json"
    text = table(runs, load(main_path) if main_path.exists() else None)
    (RESULTS / "cmaes_seeds.md").write_text(text, encoding="utf-8")
    plot(runs, RESULTS / "cmaes_convergence.png")
    sys.stdout.reconfigure(errors="replace")  # the table contains τ
    print(text)
    print("Saved results/cmaes_seeds.md and results/cmaes_convergence.png")


if __name__ == "__main__":
    main()
