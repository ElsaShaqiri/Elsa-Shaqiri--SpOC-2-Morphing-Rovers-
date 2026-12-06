"""Stages 5 and 6: curved routes, with a heading offset per scenario.

Stages 1-4 steer straight at the sample. Stage 5 lets the rover of each scenario hold its own
constant angle between its heading and the sample, wired into the network (rovers/heading.py),
so a route can bend around rough ground. The idea of per-scenario offsets comes from team
ML Actonauts' write-up of SpOC-2 (github.com/pinouche/morphing-rovers-esa); the code is ours.

Usage:
    python final.py offsets                      # stage 5 on results/solution_cmaes.npy (~15 s + check)
    python final.py offsets --init results/solution.npy --out results/solution_offsets_stage3.npy
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from rovers.fastsim import BatchSim
from rovers.heading import read_threshold, scan_offsets
from rovers.official import ROOT, official_fitness, scenarios


def _relative(path: Path) -> str:
    """Path relative to the repository (keeps local folder names out of the saved summary)."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def stage_offsets(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    result = scan_offsets(BatchSim(), np.load(args.init), coarse_deg=args.step_deg, max_deg=args.max_deg)
    seconds = time.perf_counter() - t0
    per_scenario = zip(scenarios(), result.offsets, result.start, result.scores, strict=True)

    fitness = official_fitness(result.x)
    print(f"Verified with udp.fitness(x): {fitness:.4f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, result.x)
    summary = {
        "start_fitness": round(float(result.start.mean()), 4),
        "fitness": fitness,
        "morph_threshold": round(read_threshold(result.x), 4),
        "search_seconds": round(seconds, 1),
        "candidates_per_scenario": result.candidates,
        "parameters": {k: _relative(v) if isinstance(v, Path) else v
                       for k, v in vars(args).items() if k != "func"},
        "scenarios": [{"map": m + 1, "scenario": s + 1,
                       "offset_deg": round(float(np.degrees(o)), 3),
                       "before": round(float(b), 4), "after": round(float(a), 4)}
                      for (m, s), o, b, a in per_scenario],
    }
    summary_path = args.out.with_name(args.out.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved {_relative(args.out)} and {_relative(summary_path)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=None, help="PyTorch threads (default: PyTorch's choice)")
    sub = parser.add_subparsers(dest="stage", required=True)

    p = sub.add_parser("offsets", help="stage 5: best heading offset per scenario for the given forms")
    p.add_argument("--init", type=Path, default=ROOT / "results" / "solution_cmaes.npy", help="starting solution")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "solution_offsets.npy")
    p.add_argument("--step-deg", type=float, default=1.0, help="coarse grid step (degrees)")
    p.add_argument("--max-deg", type=float, default=85.0, help="largest offset tried (degrees)")
    p.set_defaults(func=stage_offsets)

    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    args.func(args)


if __name__ == "__main__":
    main()
