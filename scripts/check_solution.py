"""Check a solution file the way ESA's platform would, and show where it loses time.

The checks, in order:

  1. the vector has 19 133 finite numbers inside the problem's bounds, and the last 7
     (pooling and activation choices) are integers (the same check as make_submission.py);
  2. ESA's ``udp.fitness`` gives the official score;
  3. every one of the 30 scenarios is run on its own: which samples were missed, and the
     worst scenarios.

With ``--expect`` the script exits with an error if the official score differs from the
given value by more than ``--tol``, so it can guard a results file in a script.

Usage:
    python scripts/check_solution.py results/solution_final.npy
    python scripts/check_solution.py results/solution_final.npy --expect 1.6396 --tol 1e-4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rovers.official import load, official_fitness, scenarios  # noqa: E402
from scripts.make_submission import check_vector  # noqa: E402


def scenario_table(x: np.ndarray) -> list[tuple[int, int, float, float]]:
    """(map, scenario, score, final distance d/d0) for each of the 30 scenarios (0-based ids, as in ESA's code)."""
    mod = load()
    rows = []
    for map_id, scenario_id in scenarios():
        distance, time = mod.udp.run_single_scenario(mod.Rover(x), map_id, scenario_id)
        rows.append((map_id, scenario_id, float((1 + distance) * time), float(distance)))
    return rows


def report(rows: list[tuple[int, int, float, float]], worst: int = 5) -> list[str]:
    """Readable summary. Maps and scenarios are numbered from 1, as in the README and results/."""
    missed = [r for r in rows if r[3] > 0]
    lines = [f"Samples reached: {len(rows) - len(missed)} / {len(rows)}"]
    for map_id, scenario_id, score, distance in missed:
        lines.append(f"  missed: map {map_id + 1}, scenario {scenario_id + 1}: d/d0 = {distance:.3f}, "
                     f"score {score:.3f}")
    lines.append(f"Worst {worst} scenarios:")
    for map_id, scenario_id, score, _ in sorted(rows, key=lambda r: -r[2])[:worst]:
        lines.append(f"  map {map_id + 1}, scenario {scenario_id + 1}: {score:.4f}")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("solution", type=Path, help=".npy file with the decision vector")
    parser.add_argument("--expect", type=float, help="fail unless the official score is this value")
    parser.add_argument("--tol", type=float, default=1e-4, help="tolerance for --expect (default 1e-4)")
    parser.add_argument("--worst", type=int, default=5, help="how many of the worst scenarios to list")
    args = parser.parse_args()

    try:
        x = check_vector(np.load(args.solution))
    except ValueError as error:
        print(f"Invalid vector: {error}")
        return 1
    print(f"Vector: {x.size} numbers, inside the bounds, integer choices OK")

    fitness = official_fitness(x)
    print(f"Official fitness (udp.fitness): {fitness:.6f}")
    rows = scenario_table(x)
    print("\n".join(report(rows, args.worst)))
    mean = float(np.mean([r[2] for r in rows]))
    if abs(mean - fitness) > 1e-6:
        print(f"Warning: the mean of the scenarios ({mean:.6f}) differs from udp.fitness")

    if args.expect is not None and abs(fitness - args.expect) > args.tol:
        print(f"FAIL: expected {args.expect} +- {args.tol}, got {fitness:.6f}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
