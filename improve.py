"""Stage 4: improve a solution with separable CMA-ES (forms + morph threshold).

Starts from the output of solve.py and searches with the batched simulator
(rovers/fastsim.py), then verifies the result with the unmodified official call.

Usage:
    python improve.py                                  # 30 min from results/solution.npy
    python improve.py --minutes 5 --init results/solution.npy --out results/solution_cmaes.npy
    python improve.py --generations 100 --seed 2     # fixed budget: same result on any machine
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from rovers.cmaes import cmaes_refine, read_threshold
from rovers.fastsim import BatchSim
from rovers.official import ROOT, official_fitness


def _relative(path: Path) -> str:
    """Path relative to the repository (keeps local folder names out of the saved summary)."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", type=Path, default=ROOT / "results" / "solution.npy", help="starting solution")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "solution_cmaes.npy")
    parser.add_argument("--minutes", type=float, default=None,
                        help="search time (default 30, or no limit when --generations is given)")
    parser.add_argument("--generations", type=int, default=None,
                        help="stop after this many generations; unlike a time limit, it does not depend "
                             "on how busy the machine is")
    parser.add_argument("--popsize", type=int, default=64)
    parser.add_argument("--sigma", type=float, default=0.3, help="initial step size of the mask values")
    parser.add_argument("--threshold", type=float, default=None,
                        help="starting morph threshold (default: read from --init; 1.0 for 'always morph')")
    parser.add_argument("--threads", type=int, default=None, help="PyTorch threads (default: PyTorch's choice)")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.minutes is None:
        args.minutes = float("inf") if args.generations else 30.0
    if args.threads:
        torch.set_num_threads(args.threads)

    t0 = time.perf_counter()
    result = cmaes_refine(np.load(args.init), args.minutes, sim=BatchSim(), popsize=args.popsize,
                          sigma=args.sigma, threshold=args.threshold, seed=args.seed,
                          max_generations=args.generations,
                          log=lambda line: print(line, flush=True))
    search_seconds = time.perf_counter() - t0

    fitness = official_fitness(result.x)
    print(f"Verified with udp.fitness(x): {fitness:.4f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, result.x)
    summary = {
        "start_fitness": round(result.start_fitness, 4),
        "fitness": fitness,
        "morph_threshold": round(read_threshold(result.x), 4),
        "search_seconds": round(search_seconds, 1),
        "generations": result.generations,
        "simulator_evaluations": result.evaluations,
        "parameters": {k: (_relative(v) if isinstance(v, Path) else None if v == float("inf") else v)
                       for k, v in vars(args).items()},
        "trace": result.trace,  # (seconds, best fitness so far, generation)
    }
    summary_path = args.out.with_name(args.out.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved {args.out} and {summary_path}")


if __name__ == "__main__":
    main()
