"""Export what the 3D viewer (docs/3d/) shows: every step of every scenario, from ESA's simulator.

For each solution this runs the official ``udp.pretty(x)``, which records the rover's position,
heading, form and speed factor at every time step, and writes them to docs/3d/data.json together
with the four forms (masks) and the scenario start and sample positions.

The height maps themselves are not exported: the viewer loads them straight from ESA's repository
(same pinned commit as scripts/fetch_challenge.py), so this project still does not redistribute them.

Usage:
    python scripts/export_viz.py                                    # the default solutions below
    python scripts/export_viz.py --solution "label=path.npy" ...    # any others
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rovers.official import ROOT, load, scenarios  # noqa: E402

COMMIT = "fac5a6a8b9c1fe8b3105a7c959a76814bbd5e0f1"  # same as scripts/fetch_challenge.py
MAP_BASE = f"https://raw.githubusercontent.com/esa/SpOC2/{COMMIT}/Morphing%20Rovers/data/Maps/"
MAP_FILES = [f"Map{i}.jpg" for i in range(1, 7)]  # names in ESA's repository
DEFAULT = [
    "Straight to the sample (stages 1-3)=results/solution.npy",
    "Final: up to 6 legs per route + a morph threshold per scenario=results/solution_final.npy",
]


def record(x: np.ndarray) -> tuple[float, list[dict]]:
    mod = load()
    score, details = mod.udp.pretty(np.asarray(x, dtype=float), verbose=False)
    runs = []
    for m, s in scenarios():
        d = details[m][s]
        goal = mod.SCENARIO_POSITIONS[m][s][2:4]
        # from the exact last position (the rounded one below can sit just outside the radius)
        last = np.array([float(d["x"][-1]), float(d["y"][-1])])
        reached = float(np.hypot(*(last - np.asarray(goal, dtype=float)))) <= mod.SAMPLE_RADIUS
        xs = [round(float(v), 1) for v in d["x"]]
        ys = [round(float(v), 1) for v in d["y"]]
        runs.append({
            "fitness": round(float(d["fitness"][0]), 4),
            "reached": bool(reached),
            "x": xs,
            "y": ys,
            "heading": [round(float(v), 1) for v in d["direction"]],
            "form": [int(v) for v in d["mode"]],
            "speed": [round(float(v), 3) for v in d["mode_efficiency"]],
        })
    return float(np.asarray(score).ravel()[0]), runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solution", action="append", help="label=path to a .npy solution (repeatable)")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "3d" / "data.json")
    args = parser.parse_args()
    mod = load()

    solutions = []
    for item in args.solution or DEFAULT:
        label, path = item.split("=", 1)
        path = Path(path) if Path(path).is_absolute() else ROOT / path
        if not path.exists():
            print(f"skipped (missing): {path.name}")
            continue
        x = np.load(path)
        fitness, runs = record(x)
        masks = np.asarray(x[:4 * 121]).reshape(4, 121)
        solutions.append({
            "label": label,
            "file": path.name,
            "fitness": round(fitness, 4),
            "reached": sum(r["reached"] for r in runs),
            "forms": [[round(float(v), 3) for v in mask] for mask in masks],
            "runs": runs,
        })
        print(f"{label}: official fitness {fitness:.4f}, {solutions[-1]['reached']}/30 samples reached")

    data = {
        "source": "ESA SpOC-2 Morphing Rovers; every step recorded with the official udp.pretty(x)",
        "mapBase": MAP_BASE,
        "maps": [{"file": f, "width": int(size[1]), "height": int(size[0])}
                 for f, size in zip(MAP_FILES, mod.udp.env.heightmap_sizes, strict=True)],
        "blur": int(mod.BLUR_SIZE),
        "sampleRadius": float(mod.SAMPLE_RADIUS),
        "maskSize": int(mod.MASK_SIZE),
        "scenarios": [{"map": m, "scenario": s,
                       "start": [round(float(v), 1) for v in mod.SCENARIO_POSITIONS[m][s][0:2]],
                       "goal": [round(float(v), 1) for v in mod.SCENARIO_POSITIONS[m][s][2:4]]}
                      for m, s in scenarios()],
        "solutions": solutions,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"Saved {args.out.relative_to(ROOT).as_posix()} ({args.out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
