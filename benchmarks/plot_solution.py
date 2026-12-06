"""Save ESA's own plots (rover forms + 30 trajectories) for a solution.

Usage:
    python benchmarks/plot_solution.py                              # results/solution.npy
    python benchmarks/plot_solution.py results/solution_cmaes.npy   # any other solution

``solution.npy`` writes results/forms.png and results/trajectories.png. Any other file adds
its own name, e.g. ``solution_cmaes.npy`` -> results/forms_cmaes.png, trajectories_cmaes.png.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rovers.official import ROOT, load  # noqa: E402


def figure_suffix(path: Path) -> str:
    """'' for solution.npy, '_cmaes' for solution_cmaes.npy, '_<stem>' for anything else."""
    stem = path.stem
    return stem[len("solution"):] if stem.startswith("solution") else f"_{stem}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("solution", nargs="?", type=Path, default=ROOT / "results" / "solution.npy")
    path = parser.parse_args().solution
    mod = load()  # sets the non-interactive matplotlib backend
    import matplotlib.pyplot as plt

    mod.udp.plot(np.load(path))  # official plotting: forms figure, then trajectories figure
    figures = [plt.figure(n) for n in plt.get_fignums()]
    for figure, name in zip(figures, ["forms", "trajectories"], strict=False):
        out = ROOT / "results" / f"{name}{figure_suffix(path)}.png"
        figure.savefig(out, dpi=110, bbox_inches="tight")
        print(f"Saved results/{out.name}")


if __name__ == "__main__":
    main()
