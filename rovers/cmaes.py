"""Stage 4: separable CMA-ES on the four forms and the morph threshold.

Stages 1-3 fix the controller and fit the forms to the terrain with a model of the cooldown.
The model is not exact: in the real simulator the rover picks its form one step early, keeps it
for 9 steps and only sees the patch under it. Stage 4 therefore searches the remaining
parameters directly against the simulator:

    theta = [ 484 mask values | morph threshold tau ]        (485 numbers)

and the chromosome is ``assemble(masks, switch_threshold=tau)``: pure-pursuit steering, morph only
when the current form runs below tau of top speed. With ``keep_network=True`` (stage 6) the
chromosome is instead the input with its forms and threshold replaced, so a network built in a
later stage (e.g. the heading offsets of stage 5) is kept exactly as it is.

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
from .controller import assemble
from .fastsim import BatchSim


def read_threshold(x: np.ndarray) -> float:
    """Morph threshold tau (1.0 for the "always morph" policy).

    Our controllers morph when ``bias + weight * efficiency > 0`` with weight < 0, so
    tau = bias / -weight (weight -SWITCH_GAIN in stage 1, -1 in the stage-5 network).
    """
    c = Chromosome(x)
    weight = float(c["output.weight"][0, 1])
    if weight == 0:
        return 1.0
    return float(c["output.bias"][0]) / -weight


def to_chromosome(theta: np.ndarray, template: np.ndarray | None = None) -> np.ndarray:
    """Forms + threshold -> chromosome: a stage-1 controller, or ``template`` with only those replaced."""
    masks = np.asarray(theta[:N_MASK_PARAMS]).reshape(4, 11, 11)
    tau = float(theta[N_MASK_PARAMS])
    if template is None:
        return assemble(masks, switch_threshold=tau)
    c = Chromosome(np.array(template, dtype=float))
    weight = float(c["output.weight"][0, 1])
    if weight == 0:
        raise ValueError("the template always morphs: it has no threshold to set")
    c.masks[...] = masks
    c["output.bias"][0] = -weight * tau
    return c.clip_to_bounds().x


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
                 seed: int = 1, keep_network: bool = False, log=print) -> CMAResult:
    """Improve the forms and the morph threshold of ``x_init`` for ``minutes`` of search.

    sigma: initial step size of the mask values (they lie in about [-5, 6]);
    threshold_sigma: initial step size of tau;
    keep_network: keep the network of ``x_init`` and change only forms and threshold (stage 6).
    """
    import cma

    sim = sim or BatchSim()
    t0 = time.perf_counter()
    theta0 = to_theta(x_init, threshold)
    best_x = np.asarray(x_init, dtype=float).copy()
    template = best_x.copy() if keep_network else None
    start_f, f0 = (float(f) for f in sim.fitness(np.stack([best_x, to_chromosome(theta0, template)])))
    best_f = start_f
    if f0 < best_f:
        best_f, best_x = f0, to_chromosome(theta0, template)
    trace = [(0.0, best_f, 0)]
    rebuilt = "with the network kept" if keep_network else "as a threshold controller"
    log(f"[cma-es] start fitness {start_f:.4f}; {rebuilt} (tau = {theta0[-1]:.3f}): {f0:.4f}")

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
        f = sim.fitness(np.stack([to_chromosome(t, template) for t in thetas]))
        es.tell(thetas, f.tolist())
        generation += 1
        i = int(np.argmin(f))
        if f[i] < best_f:
            best_f, best_x = float(f[i]), to_chromosome(thetas[i], template)
            trace.append((round(time.perf_counter() - t0, 1), round(best_f, 4), generation))
        if generation % 10 == 0:
            log(f"[cma-es] generation {generation:4d}  evaluations {es.countevals:6d}  best {best_f:.4f}  "
                f"population median {np.median(f):.4f}  threshold {read_threshold(best_x):.3f}")
    log(f"[cma-es] done after {generation} generations: {start_f:.4f} -> {best_f:.4f}")
    return CMAResult(best_x, best_f, start_f, generation, es.countevals, trace)
