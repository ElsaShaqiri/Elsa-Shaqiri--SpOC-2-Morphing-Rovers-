"""Stages 5 and 6: curved routes, with a heading offset per scenario.

Stages 1-4 steer straight at the sample. Stage 5 lets the rover of each scenario hold its own
constant angle between its heading and the sample, wired into the network (rovers/heading.py),
so a route can bend around rough ground. The idea of per-scenario offsets comes from team
ML Actonauts' write-up of SpOC-2 (github.com/pinouche/morphing-rovers-esa); the code is ours.

Stage 6 alternates the two searches: the forms were fitted to the straight routes, so they are
re-fitted to the curved ones (sep-CMA-ES with the network kept), and then the offsets are
scanned again for the new forms. Each step keeps its input as a candidate, so the score never
gets worse.

Usage:
    python final.py offsets                      # stage 5 on results/solution_cmaes.npy (~15 s + check)
    python final.py offsets --init results/solution.npy --out results/solution_offsets_stage3.npy
    python final.py cycle                        # stage 6 on results/solution_offsets.npy (3 rounds)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from rovers.cmaes import cmaes_refine
from rovers.fastsim import BatchSim
from rovers.heading import read_offsets, read_threshold, scan_offsets
from rovers.official import ROOT, official_fitness, scenarios


def _relative(path: Path) -> str:
    """Path relative to the repository (keeps local folder names out of the saved summary)."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def _parameters(args: argparse.Namespace) -> dict:
    return {k: _relative(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"}


def _save(args: argparse.Namespace, x: np.ndarray, summary: dict) -> None:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, x)
    summary_path = args.out.with_name(args.out.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved {_relative(args.out)} and {_relative(summary_path)}")


def stage_offsets(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    result = scan_offsets(BatchSim(), np.load(args.init), coarse_deg=args.step_deg, max_deg=args.max_deg)
    seconds = time.perf_counter() - t0
    per_scenario = zip(scenarios(), result.offsets, result.start, result.scores, strict=True)

    fitness = official_fitness(result.x)
    print(f"Verified with udp.fitness(x): {fitness:.4f}")
    summary = {
        "start_fitness": round(float(result.start.mean()), 4),
        "fitness": fitness,
        "morph_threshold": round(read_threshold(result.x), 4),
        "search_seconds": round(seconds, 1),
        "candidates_per_scenario": result.candidates,
        "parameters": _parameters(args),
        "scenarios": [{"map": m + 1, "scenario": s + 1,
                       "offset_deg": round(float(np.degrees(o)), 3),
                       "before": round(float(b), 4), "after": round(float(a), 4)}
                      for (m, s), o, b, a in per_scenario],
    }
    _save(args, result.x, summary)


def stage_cycle(args: argparse.Namespace) -> None:
    sim = BatchSim()
    x = np.load(args.init)
    start = sim.run(x[None])["fitness"][0]
    print(f"[cycle] start {start.mean():.4f}")
    t0 = time.perf_counter()
    rounds = []
    for r in range(args.rounds):
        forms = cmaes_refine(x, minutes=float("inf"), sim=sim, popsize=args.popsize,
                             max_generations=args.generations, seed=args.seed + r, keep_network=True)
        scan = scan_offsets(sim, forms.x, coarse_deg=args.step_deg, max_deg=args.max_deg)
        x = scan.x
        rounds.append({"round": r + 1, "after_forms": round(forms.fitness, 4), "generations": forms.generations,
                       "after_offsets": round(float(scan.scores.mean()), 4)})
        print(f"[cycle] round {r + 1}: forms {forms.start_fitness:.4f} -> {forms.fitness:.4f}, "
              f"offsets -> {scan.scores.mean():.4f}")
    seconds = time.perf_counter() - t0
    end = sim.run(x[None])["fitness"][0]

    fitness = official_fitness(x)
    print(f"Verified with udp.fitness(x): {fitness:.4f}")
    per_scenario = zip(scenarios(), read_offsets(x), start, end, strict=True)
    summary = {
        "start_fitness": round(float(start.mean()), 4),
        "fitness": fitness,
        "morph_threshold": round(read_threshold(x), 4),
        "search_seconds": round(seconds, 1),
        "rounds": rounds,
        "parameters": _parameters(args),
        "scenarios": [{"map": m + 1, "scenario": s + 1,
                       "offset_deg": round(float(np.degrees(o)), 3),
                       "before": round(float(b), 4), "after": round(float(a), 4)}
                      for (m, s), o, b, a in per_scenario],
    }
    _save(args, x, summary)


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

    p = sub.add_parser("cycle", help="stage 6: forms (sep-CMA-ES, network kept) <-> offset scan, in rounds")
    p.add_argument("--init", type=Path, default=ROOT / "results" / "solution_offsets.npy", help="starting solution")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "solution_cycle.npy")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--generations", type=int, default=150, help="CMA-ES generations per round")
    p.add_argument("--popsize", type=int, default=64)
    p.add_argument("--seed", type=int, default=1, help="round r uses seed + r - 1")
    p.add_argument("--step-deg", type=float, default=1.0, help="coarse grid step of the offset scan (degrees)")
    p.add_argument("--max-deg", type=float, default=85.0, help="largest offset tried (degrees)")
    p.set_defaults(func=stage_cycle)

    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    args.func(args)


if __name__ == "__main__":
    main()
