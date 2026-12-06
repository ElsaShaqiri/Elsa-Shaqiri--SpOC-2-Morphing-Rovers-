"""Write a solution as a submission file for ESA's Optimise platform (optimize.esa.int).

The platform expects a JSON list with one object per submission:

    [{"decisionVector": [19 133 numbers], "problem": "morphing-rovers",
      "challenge": "spoc-2-morphing-rovers", "name": "...", "description": "..."}]

Before writing, the vector is checked against the problem's bounds and scored with ESA's
``udp.fitness``; the score goes into the description, so the upload can be compared with it.
Python's json module writes floats with ``repr``, so the numbers read back bit for bit.

Usage:
    python scripts/make_submission.py results/solution_offsets.npy
    python scripts/make_submission.py results/solution_final.npy --name final --out results/submission_final.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rovers.chromosome import N_HYPER  # noqa: E402
from rovers.official import ROOT, load, official_fitness  # noqa: E402

CHALLENGE = "spoc-2-morphing-rovers"
PROBLEM = "morphing-rovers"


def check_vector(x) -> np.ndarray:
    """The vector as float64, or ValueError if the platform would reject it."""
    x = np.asarray(x, dtype=float)
    lower, upper = (np.asarray(b, dtype=float) for b in load().udp.get_bounds())
    if x.shape != lower.shape:
        raise ValueError(f"expected {lower.size} numbers, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("the vector contains NaN or infinite values")
    outside = np.flatnonzero((x < lower) | (x > upper))
    if outside.size:
        raise ValueError(f"{outside.size} values outside the bounds, first at index {outside[0]}")
    if not np.array_equal(x[-N_HYPER:], np.round(x[-N_HYPER:])):
        raise ValueError("the last 7 values (pooling and activation choices) must be integers")
    return x


def submission(x, name: str = "", description: str = "") -> list[dict]:
    return [{"decisionVector": check_vector(x).tolist(), "problem": PROBLEM, "challenge": CHALLENGE,
             "name": name, "description": description}]


def write_submission(x, path: Path, name: str = "", description: str = "") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(submission(x, name, description)), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("solution", type=Path, help=".npy file with the decision vector")
    parser.add_argument("--name", help="submission title (default: the file name)")
    parser.add_argument("--description", default="", help="text placed before the official score")
    parser.add_argument("--out", type=Path, help="default: results/submission_<name>.json")
    args = parser.parse_args()

    x = check_vector(np.load(args.solution))
    name = args.name or args.solution.stem
    fitness = official_fitness(x)
    print(f"Official fitness (udp.fitness): {fitness:.6f}")
    description = " ".join(filter(None, [args.description, f"Local udp.fitness: {fitness:.6f}."]))
    out = write_submission(x, args.out or ROOT / "results" / f"submission_{name}.json", name, description)
    print(f"Wrote {out.resolve().relative_to(ROOT).as_posix() if out.resolve().is_relative_to(ROOT) else out}")


if __name__ == "__main__":
    main()
