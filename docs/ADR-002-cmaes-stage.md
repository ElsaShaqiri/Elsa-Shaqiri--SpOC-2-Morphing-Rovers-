# ADR-002: Stage 4, separable CMA-ES with a batched simulator

**Status:** Accepted; extended by [ADR-003](ADR-003-curved-routes.md) (stages 5-7, final result 1.6396)
**Date:** 2026-11-29
**Extends:** [ADR-001](ADR-001-algorithm-choice.md)

## Context

ADR-001 rejected CMA-ES (Option B) because of its **evaluation count**: at ~3.5 s per official evaluation,
the 10^4+ evaluations it needs would take more than a day. ADR-001 also left two known weaknesses:

- stages 2-3 fit the forms with a *model* of the morphing cooldown, and the model is not exact;
- the morph policy was fixed by hand ("always morph").

What changed is the cost of one evaluation. `rovers/fastsim.py` re-implements the official simulation
step by step on tensors of shape [30 scenarios x P chromosomes]. For our controllers (convolution weights
all zero) it gives the same per-scenario scores as ESA's code (`tests/test_fastsim.py`):

| Evaluator | Time per chromosome | Speed-up |
|---|---|---|
| official `udp.fitness`, 1 process | ~12 s | 1x |
| official, 30 scenarios over 11 processes | ~3.4 s | 3.5x |
| `fastsim`, 64 chromosomes per batch | ~0.054 s | ~225x |

Measured on our two solutions with `benchmarks/timing.py` (updated 2026-12-04, see
[results/timing.md](../results/timing.md)).

## Decision

Add a **stage 4** after stage 3 (optional when this was decided; part of the pipeline since ADR-003): separable CMA-ES (`cma` package, `CMA_diagonal`) on the
485 numbers left free by stage 1, the 484 mask values plus the morph threshold τ. Each candidate is
turned into a full chromosome with the stage-1 controller (`assemble(masks, switch_threshold=τ)`), so the
search never touches the 18 642 network weights.

- population 64, initial step 0.3 for mask values (they lie in about [-5, 6]) and 0.1 for τ;
- warm start from the stage-3 solution;
- elitist wrapper: the input is scored first and only a strictly better candidate replaces it;
- fixed time budget (default 30 min) or, for runs that must be comparable across machines, a fixed
  number of generations (`--generations`); then verification with the unmodified `udp.fitness(x)`.

Stages 1-3 stay the default pipeline (`solve.py`, ~2 min). Stage 4 is a separate command (`improve.py`).

## Options considered

| Option | Why (not) |
|---|---|
| Full CMA-ES on 485 variables | the 485 x 485 covariance fits in memory, but sampling costs O(n²) and learning ~118 000 covariance entries needs many more evaluations (not tested here) |
| **sep-CMA-ES (chosen)** | O(n) memory and time per generation; learns a step size per variable, and only n = 485 numbers have to be learned |
| (1+1)-ES (already in the benchmark) | one candidate per step cannot use the batched simulator's parallelism |
| more Lloyd iterations (stage 3) | stage 3 had already stopped on its own: in its 4th iteration no step size improved the score |

## Results (official fitness, lower is better)

| | Fitness | Time | Evaluations |
|---|---|---|---|
| stage 3 (ADR-001 result) | 2.0628 | ~2 min | 13 official |
| **+ stage 4, sep-CMA-ES** | **2.0314** | 30 min | 29 568 batched (462 generations) |

The same 29 568 evaluations with the official 11-process evaluator would have taken about 28 hours.
The search was still improving slowly at the end (2.0322 → 2.0314 over the last 75 s).

The threshold ended at τ = 1.16. The efficiency is at most 1, so τ > 1 means "always morph", the same policy
as ADR-001. The 1.5% gain comes entirely from the forms, adjusted to the real cooldown behaviour.

### Seed check (added 2026-12-05)

One run could be a lucky seed. We repeated stage 4 with seeds 1, 2 and 3 and a budget of 100
generations each (6 400 evaluations; a generation budget, unlike a time budget, does not depend on how
busy the machine is):

| Seed | Fitness after 100 generations (official) | τ |
|---|---|---|
| 1 | 2.0480 | 1.05 |
| 2 | 2.0476 | 1.15 |
| 3 | 2.0498 | 1.13 |

Every seed improves on stage 3 by 0.013–0.015 and the seeds differ by at most 0.002, so the gain is
reproducible. Every seed also ends with τ > 1, the "always morph" policy. The main run's 2.0314 comes
from its longer budget (462 generations). Table and chart: `results/cmaes_seeds.md`,
`results/cmaes_convergence.png` (`benchmarks/plot_cmaes.py`).

## Consequences

- **Better:** the result improves without changing the method's structure, and the never-worse guarantee
  is kept.
- **Worse:** stage 4 costs 15x the time of stages 1-3 for a 1.5% gain. Most of the quality still comes
  from the decomposition (7.98 → 2.06); CMA-ES only polishes it.
- **Enables:** with a fast evaluator, search over other small parts of the network (for example the
  steering channel) becomes affordable. *Update (2026-12-07):* this is what
  [ADR-003](ADR-003-curved-routes.md) does. Stages 5-7 search the steering of each scenario (heading
  offsets, then legs) with `fastsim` and take the score from 2.031 to the final 1.6396. Stage 6 also ran
  sep-CMA-ES on the forms again, for the curved routes, and found no better forms.
- **Limitation:** `fastsim` is only exact while the convolution weights are zero. A search that uses the
  convolutional path must confirm its results with the official code.
