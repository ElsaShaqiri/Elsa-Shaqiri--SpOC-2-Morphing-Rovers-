# Documents

Where to read what. The [main README](../README.md) gives the overview, the results and how to run.

| Document | What it is for | Read it when |
|---|---|---|
| [algorithm.md](algorithm.md) | Stages 1-4 stated precisely: construction, pseudocode, convergence and monotonicity proofs, costs | you want the algorithm and why it is correct |
| [ADR-001](ADR-001-algorithm-choice.md) | Decision record: why decomposition + Lloyd (k-means) instead of a black-box search of all 19 133 variables, with the options compared | you want the reasoning behind the design |
| [ADR-002](ADR-002-cmaes-stage.md) | Decision record for stage 4: sep-CMA-ES on the forms with a batched simulator | you want to know why and how CMA-ES became affordable |
| [ADR-003](ADR-003-curved-routes.md) | Decision record for stages 5-7: curved routes, legs and a morph threshold per scenario, wired into the network | you want the step from 2.03 to the final 1.6396 |
| [reproduce.md](reproduce.md) | Every file in `results/`: the command that writes it, the number it should give, how long it takes | you want to check or regenerate a result |
| [3d/](3d/) | Source of the 3D viewer ([open it](https://elsashaqiri.github.io/Elsa-Shaqiri--SpOC-2-Morphing-Rovers-/3d/)) | you want to watch the rover drive the 30 routes |

Suggested order for a first reading: the main README, then `algorithm.md`, then ADR-001 to ADR-003 in order.
`reproduce.md` is for checking the numbers.
