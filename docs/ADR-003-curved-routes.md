# ADR-003: Stages 5-7, curved routes and a morph threshold per scenario

**Status:** Accepted
**Date:** 2026-12-06
**Extends:** [ADR-001](ADR-001-algorithm-choice.md), [ADR-002](ADR-002-cmaes-stage.md)

## Context

After stage 4 the rover still drives straight at the sample (2.031). ADR-001 left terrain-aware
steering as future work because it needs the convolutional part of the network. That makes the
search space huge, and `rovers/fastsim.py` is then no longer exact. Two observations open a cheaper way:

1. **The network can tell the scenarios apart.** On step 0 every rover faces east, so the input
   "angle to the sample / π" is a different number in each of the 30 scenarios (closest pair 0.0026
   apart). Steep Hardtanh neurons turn it into 30 exact ±1 steps, and a recurrent neuron with weight 1
   keeps any per-scenario value for the whole run. Team ML Actonauts used this to give each scenario
   its own heading offset ([github.com/pinouche/morphing-rovers-esa](https://github.com/pinouche/morphing-rovers-esa));
   our construction and code are our own.
2. **The scenarios are independent.** A per-scenario parameter only acts in its own scenario. One
   batch of P candidate rows can therefore try P values in all 30 scenarios at once, and each scenario
   keeps its own best. One batch does the work of P^30 combinations, and no scenario ever gets worse.

## Decision

Wire the route of each scenario into the network, and search it with the batched simulator:

| Stage | What each scenario gets | Search |
|---|---|---|
| 5 (`heading.py`) | one constant angle between heading and sample | 1° grid over ±85°, then a fine grid |
| 6 (`cmaes.py`) | forms and threshold re-fitted to the curved routes (network kept) | sep-CMA-ES ↔ offset scan |
| 7 (`legs.py`) | up to 6 legs, switched when the distance left drops below B_j; its own morph threshold | coordinate sweeps + random rows, per scenario |

All values are rounded so that every sum in the network is exact in float32: offsets to 2^-12·π,
switch points and thresholds to 2^-12. The batched simulator then reproduces ESA's evaluator bit for
bit (tests in `tests/test_heading.py`, `tests/test_fastsim.py` and `tests/test_legs.py`). The weights
are bounded by 100, so one gate neuron cannot switch sharply. Three gates in a row do, which delays
each switch by 4 steps (44 px at most). The simulator models that delay exactly.

## Options considered

| Option | Why (not) |
|---|---|
| Terrain-aware steering with the conv layers | the right long-term idea, but 18 000+ weights, and batched convolutions round differently, so the fast simulator would no longer match the official one |
| One global offset for all routes | the best offset differs per route (−19° to +19°) |
| CMA-ES on all per-scenario parameters jointly | not needed: the scenarios are independent, so per-scenario coordinate search in batches is exact and far cheaper |
| More legs | 5 switch points × 7 neurons + 5 = 40 = the whole recurrent layer |
| Re-fitting the forms (stage 6) | tried. The population median stays 1.5-3% worse than the incumbent, and in 450 generations nothing better was found. The forms sit at a narrow local optimum |

## Results (official `udp.fitness`, lower is better)

Pipeline in this repository (`final.py`, from `results/solution_cmaes.npy`). The last row is the final
solution, `results/solution_final.npy` (= `results/solution_legs.npy`):

| Stage | Fitness | Search time |
|---|---|---|
| 4: sep-CMA-ES (ADR-002) | 2.0314 | 30 min |
| 5: one offset per scenario | 1.8104 | 14 s |
| 6: forms ↔ offsets cycle | 1.8098 | 36 min |
| **7: up to 6 legs + a threshold per scenario** | **1.6396** | 14 min (7 449 candidate rows) |

Before stage 7 was written into `final.py`, the same ideas were tried step by step on an exploratory
run of stages 4-6 (another stage-4 run, 2.0285). That run added the legs first and the thresholds last,
and it ended a little higher:

| Step | Fitness |
|---|---|
| stages 4-6 (other run) | 2.0285 → 1.8045 → 1.7968 |
| + 5 legs (4 switch points) | 1.6974 |
| + 6 legs (5 switch points), 3 rounds | 1.6603 |
| + a morph threshold per scenario, 3 rounds | 1.6421 |

Searching all the parameters together from the start, as `search_legs` does, did better (1.6396 from a
worse start, 1.8098).

Public leaderboard for comparison (Nov 2026): 1.856, 1.939, 1.943, 2.021, 2.035, ...

## Consequences

- **The controller is a lookup table for the 30 known scenarios.** It recognises a scenario by its
  first angle input and replays a route planned offline for it. On a new map or a new start, it
  would fall back to whatever offsets the nearest code gets. The challenge scores exactly these 30
  scenarios, so this is legitimate here, but it is planning, not a rover that sees the terrain.
- The routes are still sequences of constant-angle legs (pieces of equiangular spirals). A rover
  that reacts to the terrain it sees, through the convolutional layers, is the remaining step.
- Every stage keeps its input as a candidate and the final vector is checked with ESA's unmodified
  `udp.fitness`, so the reported numbers are the official ones.
