# Reproducing every file in `results/`

Run the commands from the repository root after the set-up in the README ("How to run"), including
`python scripts/fetch_challenge.py`. Times were measured on a 12-thread laptop CPU (torch CPU build);
other machines will differ. "Fitness" is ESA's official `udp.fitness` (lower is better).

## The solutions, in pipeline order

Each stage starts from the file of the stage before it (the `--init` default), so run them in this order.
`python run_all.py` runs the whole chain in one go and writes the same files into `results/run_all/`.

| File | Command | Expected fitness | Time |
|---|---|---|---|
| `solution.npy`, `summary.json` | `python solve.py` | 2.0628 (13 official evaluations) | ~2 min |
| `solution_cmaes.npy` (+ `_summary.json`) | `python improve.py --minutes 30` | 2.0314 | 30 min |
| `solution_offsets.npy` (+ `_summary.json`) | `python final.py offsets` | 1.8104 | ~1 min (14 s of search) |
| `solution_cycle.npy` (+ `_summary.json`) | `python final.py cycle` | 1.8098 | ~36 min |
| `solution_legs.npy` (+ `_summary.json`) | `python final.py legs` | **1.6396** | ~14 min |
| `solution_final.npy` | `cp results/solution_legs.npy results/solution_final.npy` | **1.6396** | - |
| `submission_final.json` | `python scripts/make_submission.py results/solution_final.npy --name final --out results/submission_final.json` | 1.639644 in the description | ~30 s |

Stage 4 stops after a fixed number of **minutes**, so a slower or faster machine runs a different number of
generations (462 here) and ends near, not exactly at, 2.0314. For a run that gives the same number on any
machine, fix the number of generations instead, as in the seed runs below. The later stages search from
whatever stage 4 produced, so their numbers move with it.

To check a solution file without re-running anything:

```bash
python scripts/check_solution.py results/solution_final.npy --expect 1.6396
```

## Stage 4 seed runs (`results/cmaes_seeds/`)

| File | Command | Expected fitness | Time |
|---|---|---|---|
| `solution_seed1.npy` (+ `_summary.json`) | `python improve.py --generations 100 --seed 1 --out results/cmaes_seeds/solution_seed1.npy` | 2.0480 | ~8 min |
| `solution_seed2.npy` (+ `_summary.json`) | the same with `--seed 2` and `solution_seed2.npy` | 2.0476 | ~8 min |
| `solution_seed3.npy` (+ `_summary.json`) | the same with `--seed 3` and `solution_seed3.npy` | 2.0498 | ~9 min |
| `cmaes_seeds.md`, `cmaes_convergence.png` | `python benchmarks/plot_cmaes.py` | table and chart of the three runs | seconds |

## Benchmarks and figures

| File | Command | What it shows | Time |
|---|---|---|---|
| `benchmark.json`, `benchmark.md` | `python benchmarks/compare.py --evals 100` | random search and (1+1)-ES at 100 evaluations against stages 1-3 | ~25 min |
| `convergence.png` | `python benchmarks/compare.py --plot-only` | best fitness against time, all methods and stages 4-7 | seconds |
| `forms.png`, `trajectories.png` | `python benchmarks/plot_solution.py` | the 4 forms and the 30 routes of stage 3 | ~1 min |
| `forms_cmaes.png`, `trajectories_cmaes.png` | `python benchmarks/plot_solution.py results/solution_cmaes.npy` | the same for stage 4 | ~1 min |
| `trajectories_final.png` | `python benchmarks/plot_solution.py results/solution_final.npy` | the 30 routes of the final rover (it also writes `forms_final.png`, not kept: the final forms are the stage-4 forms) | ~1 min |
| `scenario_comparison.md/.png` | `python benchmarks/compare_solutions.py` | stage 3 against stage 4, scenario by scenario | ~1 min |
| `scenario_comparison_final.md/.png` | `python benchmarks/compare_solutions.py results/solution.npy results/solution_final.npy` | stage 3 against the final rover | ~1 min |
| `timing.json`, `timing.md` | `python benchmarks/timing.py` | cost of one evaluation per evaluator | ~5 min |
| `scaling.md`, `scaling.png` | `python benchmarks/scaling.py` | time of one Lloyd iteration against the number of patches | ~3 min |
| `seeding.md` | `python benchmarks/seeding.py` | k-means++ against uniform random seeding, 10 seeds each | ~4 min |

`timing.md` depends on the machine and on its load: two runs on the same laptop differed by up to 50% when
other programs were busy. The number of simulated steps in it does not depend on the machine.

## The 3D viewer data

`docs/3d/data.json` is written by `python scripts/export_viz.py`, which records every step of every scenario
with ESA's own simulator for the stage-3 and the final solution (about a minute).
