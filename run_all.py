"""The whole pipeline, stages 1-7, with one command.

Runs the stage scripts one after the other, each starting from the file the previous one wrote,
then checks the final solution with ESA's udp.fitness:

    stages 1-3   solve.py              ~2 min    -> solution.npy          (2.063)
    stage 4      improve.py            30 min    -> solution_cmaes.npy    (2.031)
    stage 5      final.py offsets      ~1 min    -> solution_offsets.npy  (1.810)
    stage 6      final.py cycle        ~36 min   -> solution_cycle.npy    (1.810)
    stage 7      final.py legs         ~14 min   -> solution_legs.npy     (1.640)
                 copy                            -> solution_final.npy
                 scripts/check_solution.py

The numbers are those of the run in results/. Stage 4 stops after a number of minutes, so on
another machine it runs a different number of generations and the later numbers move with it
(docs/reproduce.md).

The files go to results/run_all/ by default, so the committed results are not overwritten.
Each stage keeps its file, so a stopped run can go on with --from.

Usage:
    python run_all.py                          # everything, about 85 minutes
    python run_all.py --from 5                 # stages 5-7, from results/run_all/solution_cmaes.npy
    python run_all.py --out results/my_run --minutes 10
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = (1, 4, 5, 6, 7)


def steps(out: Path, minutes: float) -> list[tuple[int, str, list[str], Path]]:
    """(first stage, label, command, file it writes) for every step of the pipeline."""
    def f(name: str) -> str:
        return str(out / f"{name}.npy")

    return [
        (1, "stages 1-3: steering, clustering, simulator-in-the-loop Lloyd",
         ["solve.py", "--out", str(out)], out / "solution.npy"),
        (4, "stage 4: sep-CMA-ES on the forms",
         ["improve.py", "--init", f("solution"), "--out", f("solution_cmaes"), "--minutes", str(minutes)],
         out / "solution_cmaes.npy"),
        (5, "stage 5: a heading offset per scenario",
         ["final.py", "offsets", "--init", f("solution_cmaes"), "--out", f("solution_offsets")],
         out / "solution_offsets.npy"),
        (6, "stage 6: forms <-> offsets cycle",
         ["final.py", "cycle", "--init", f("solution_offsets"), "--out", f("solution_cycle")],
         out / "solution_cycle.npy"),
        (7, "stage 7: routes of several legs, a threshold per scenario",
         ["final.py", "legs", "--init", f("solution_cycle"), "--out", f("solution_legs")],
         out / "solution_legs.npy"),
    ]


def fitness_of(npy: Path) -> float | None:
    """The fitness each stage writes into its summary (summary.json for stages 1-3)."""
    summary = npy.with_name("summary.json") if npy.stem == "solution" else npy.with_name(npy.stem + "_summary.json")
    if not summary.exists():
        return None
    return float(json.loads(summary.read_text(encoding="utf-8"))["fitness"])


def run(script_and_args: list[str]) -> None:
    command = [sys.executable, str(ROOT / script_and_args[0]), *script_and_args[1:]]
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "run_all", help="folder for all files")
    parser.add_argument("--from", dest="start", type=int, choices=STAGES, default=1,
                        help="first stage to run; the earlier files must already be in --out")
    parser.add_argument("--minutes", type=float, default=30.0, help="search time of stage 4")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    plan = steps(out, args.minutes)
    todo = [s for s in plan if s[0] >= args.start]
    before = [s for s in plan if s[0] < args.start]
    if before and not before[-1][3].exists():
        print(f"--from {args.start} needs {before[-1][3]}; run the earlier stages first.")
        return 1

    t0 = time.perf_counter()
    for _, label, command, _ in todo:
        print(f"\n=== [{(time.perf_counter() - t0) / 60:5.1f} min] {label} ===", flush=True)
        run(command)

    final = out / "solution_final.npy"
    shutil.copyfile(out / "solution_legs.npy", final)
    print(f"\n=== [{(time.perf_counter() - t0) / 60:5.1f} min] check of {final.name} with udp.fitness ===",
          flush=True)
    run(["scripts/check_solution.py", str(final)])

    print("\nFitness after each stage (lower is better):")
    for _, label, _, npy in plan:
        value = fitness_of(npy)
        print(f"  {label:<62} {'-' if value is None else f'{value:.4f}'}")
    print(f"Total time: {(time.perf_counter() - t0) / 60:.1f} min. Final solution: {final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
