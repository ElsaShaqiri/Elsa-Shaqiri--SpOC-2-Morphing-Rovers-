"""Measure how long one evaluation takes with each evaluator, and why it varies.

    official, 1 process     udp.fitness(x), the plain official call
    official, N processes   rovers.official.Evaluator (30 scenarios spread over N workers)
    fastsim, batch of 64    rovers.fastsim.BatchSim (our solutions only: it needs zero conv weights)

The cost of one evaluation depends on the rover: every scenario runs until the sample is
reached or 500 steps have passed, so a rover that arrives early is cheaper to simulate. The
script therefore also counts the simulated steps and reports the cost per step.

Usage:  python benchmarks/timing.py [--repeats 3] [--workers N]
Writes results/timing.json and results/timing.md. Takes about 5 minutes.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rovers.chromosome import N_MASK_PARAMS  # noqa: E402
from rovers.fastsim import BatchSim  # noqa: E402
from rovers.official import ROOT, Evaluator, load, scenarios  # noqa: E402

RESULTS = ROOT / "results"


def best_time(fn, repeats: int) -> float:
    """Shortest of `repeats` runs: the least disturbed by other work on the machine."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def count_steps(x: np.ndarray) -> int:
    """Simulated time steps over the 30 scenarios, using the official loop."""
    mod = load()
    steps = 0

    class CountingRover(mod.Rover):
        def update_rover_state(self, *args):
            nonlocal steps
            steps += 1
            super().update_rover_state(*args)

    rover = CountingRover(np.asarray(x, dtype=float))
    for map_id, scenario_id in scenarios():
        mod.udp.run_single_scenario(rover, map_id, scenario_id)
    return steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, default=None, help="official pool size (default: CPUs - 1)")
    args = parser.parse_args()

    mod = load()
    rovers = {
        "ESA example rover": np.asarray(mod.udp.example(), dtype=float),
        "stage 3 (solution.npy)": np.load(RESULTS / "solution.npy"),
        "stage 4 (solution_cmaes.npy)": np.load(RESULTS / "solution_cmaes.npy"),
    }
    rows = {}

    for name, x in rovers.items():
        steps = count_steps(x)
        seconds = best_time(lambda x=x: mod.udp.fitness(x), args.repeats)
        rows[name] = {"steps": steps, "official_1_process_s": round(seconds, 2),
                      "ms_per_step": round(1000 * seconds / steps, 2)}
        print(f"{name}: {steps} steps, official 1 process {seconds:.2f} s", flush=True)

    t0 = time.perf_counter()
    with Evaluator(args.workers) as ev:
        ev.fitness(rovers["ESA example rover"])  # warm-up: workers import torch and load the maps
        startup = time.perf_counter() - t0
        for name, x in rovers.items():
            seconds = best_time(lambda x=x: ev.fitness(x), args.repeats)
            rows[name]["official_pool_s"] = round(seconds, 2)
            print(f"{name}: official {ev.workers} processes {seconds:.2f} s", flush=True)
        workers = ev.workers

    sim = BatchSim()
    rng = np.random.default_rng(0)
    for name in ("stage 3 (solution.npy)", "stage 4 (solution_cmaes.npy)"):
        X = np.repeat(rovers[name][None], 64, axis=0)
        X[:, :N_MASK_PARAMS] += rng.normal(0, 0.3, (64, N_MASK_PARAMS))  # a CMA-ES-like population
        sim.fitness(X[:2])  # warm-up
        seconds = best_time(lambda X=X: sim.fitness(X), args.repeats)
        rows[name]["fastsim_batch64_s"] = round(seconds, 2)
        rows[name]["fastsim_per_chromosome_s"] = round(seconds / 64, 3)
        print(f"{name}: fastsim 64 chromosomes {seconds:.2f} s", flush=True)

    report = {
        "machine": {"cpus": os.cpu_count(), "processor": platform.processor(),
                    "python": platform.python_version(), "torch": torch.__version__,
                    "torch_threads_1_process": torch.get_num_threads()},
        "workers": workers,
        "pool_startup_s": round(startup, 1),
        "repeats": args.repeats,
        "rovers": rows,
    }
    (RESULTS / "timing.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        f"| Rover | Simulated steps (30 scenarios) | Official, 1 process | Official, {workers} processes "
        "| fastsim, per chromosome (batch of 64) |",
        "|---|---|---|---|---|",
    ]
    for name, r in rows.items():
        if "fastsim_per_chromosome_s" in r:
            fast = f"{r['fastsim_per_chromosome_s']:.3f} s"
        else:
            fast = "not exact (conv weights)"
        lines.append(f"| {name} | {r['steps']} | {r['official_1_process_s']:.1f} s ({r['ms_per_step']:.1f} ms/step) "
                     f"| {r['official_pool_s']:.2f} s | {fast} |")
    lines += ["", f"Best of {args.repeats} runs. Pool start-up (not included above): {startup:.1f} s. "
              f"{os.cpu_count()} logical CPUs, torch {torch.__version__}."]
    (RESULTS / "timing.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
