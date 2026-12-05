"""Stage 4: separable CMA-ES on the four forms and the morph threshold.

Stages 1-3 fix the controller and fit the forms to the terrain with a model of the cooldown.
The model is not exact: in the real simulator the rover picks its form one step early, keeps it
for 9 steps and only sees the patch under it. Stage 4 therefore searches the remaining
parameters directly against the simulator:

    theta = [ 484 mask values | morph threshold tau ]        (485 numbers)

and the chromosome is always ``assemble(masks, switch_threshold=tau)``: pure-pursuit steering,
morph only when the current form runs below tau of top speed.

Why CMA-ES is affordable now (see docs/ADR-001): ``rovers.fastsim`` scores 64 chromosomes in
about 4 s, and the *separable* variant keeps only the diagonal of the covariance matrix, so its
cost per generation is O(n) in memory and time instead of O(n^2) / O(n^3).

The search is elitist from the outside: the input is scored first and a candidate replaces the
best only if it is strictly better, so the result is never worse than the input.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .chromosome import N_MASK_PARAMS, Chromosome
from .controller import SWITCH_GAIN, assemble
from .fastsim import BatchSim


def read_threshold(x: np.ndarray) -> float:
    """Morph threshold tau of a stage-1 controller (1.0 for the "always morph" policy)."""
    c = Chromosome(x)
    if c["output.weight"][0, 1] == 0:
        return 1.0
    return float(c["output.bias"][0]) / SWITCH_GAIN


def to_chromosome(theta: np.ndarray) -> np.ndarray:
    masks = np.asarray(theta[:N_MASK_PARAMS]).reshape(4, 11, 11)
    return assemble(masks, switch_threshold=float(theta[N_MASK_PARAMS]))


def to_theta(x: np.ndarray, threshold: float | None = None) -> np.ndarray:
    tau = read_threshold(x) if threshold is None else threshold
    return np.concatenate([np.asarray(x[:N_MASK_PARAMS], dtype=float), [tau]])


@dataclass
class CMAResult:
    x: np.ndarray
    fitness: float
    start_fitness: float
    generations: int
    evaluations: int
    # (seconds, best fitness so far, generation); the start entry has generation 0
    trace: list[tuple[float, float, int]] = field(default_factory=list)


def cmaes_refine(x_init: np.ndarray, minutes: float = 30.0, *, sim: BatchSim | None = None,
                 popsize: int = 64, sigma: float = 0.3, threshold_sigma: float = 0.1,
                 threshold: float | None = None, max_generations: int | None = None,
                 seed: int = 1, log=print) -> CMAResult:
    """Improve the forms and the morph threshold of ``x_init`` for ``minutes`` of search.

    sigma: initial step size of the mask values (they lie in about [-5, 6]);
    threshold_sigma: initial step size of tau.
    """
    import cma

    sim = sim or BatchSim()
    t0 = time.perf_counter()
    theta0 = to_theta(x_init, threshold)
    best_x = np.asarray(x_init, dtype=float).copy()
    start_f, f0 = (float(f) for f in sim.fitness(np.stack([best_x, to_chromosome(theta0)])))
    best_f = start_f
    if f0 < best_f:
        best_f, best_x = f0, to_chromosome(theta0)
    trace = [(0.0, best_f, 0)]
    log(f"[cma-es] start fitness {start_f:.4f}; as a threshold controller (tau = {theta0[-1]:.3f}): {f0:.4f}")

    stds = np.concatenate([np.full(N_MASK_PARAMS, sigma), [threshold_sigma]])
    es = cma.CMAEvolutionStrategy(theta0, 1.0, {
        "CMA_diagonal": True, "CMA_stds": stds, "popsize": popsize, "seed": seed,
        "verbose": -9, "maxfevals": 10 ** 9})
    deadline = t0 + 60 * minutes
    generation = 0
    while time.perf_counter() < deadline and not es.stop():
        if max_generations is not None and generation >= max_generations:
            break
        thetas = [np.asarray(t) for t in es.ask()]
        f = sim.fitness(np.stack([to_chromosome(t) for t in thetas]))
        es.tell(thetas, f.tolist())
        generation += 1
        i = int(np.argmin(f))
        if f[i] < best_f:
            best_f, best_x = float(f[i]), to_chromosome(thetas[i])
            trace.append((round(time.perf_counter() - t0, 1), round(best_f, 4), generation))
        if generation % 10 == 0:
            log(f"[cma-es] generation {generation:4d}  evaluations {es.countevals:6d}  best {best_f:.4f}  "
                f"population median {np.median(f):.4f}  threshold {read_threshold(best_x):.3f}")
    log(f"[cma-es] done after {generation} generations: {start_f:.4f} -> {best_f:.4f}")
    return CMAResult(best_x, best_f, start_f, generation, es.countevals, trace)
