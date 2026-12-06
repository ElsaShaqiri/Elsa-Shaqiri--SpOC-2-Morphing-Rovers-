"""Stages 4 and 6 (separable CMA-ES): parameter encoding and the never-worse guarantee.

Run:  python -m unittest tests.test_cmaes -v
(needs the official files: python scripts/fetch_challenge.py)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rovers.chromosome import N_MASK_PARAMS, layout  # noqa: E402
from rovers.cmaes import cmaes_refine, read_threshold, to_chromosome, to_theta  # noqa: E402
from rovers.controller import assemble  # noqa: E402
from rovers.fastsim import BatchSim  # noqa: E402
from rovers.heading import quantize_offsets, read_offsets, wired_chromosome  # noqa: E402


def stage5_chromosome(seed: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return wired_chromosome(rng.normal(1, 3, (4, 11, 11)), quantize_offsets(rng.uniform(-0.4, 0.4, 30)), 0.8)


class TestEncoding(unittest.TestCase):
    def test_threshold_round_trip(self):
        masks = np.random.default_rng(0).normal(1, 3, (4, 11, 11))
        x = assemble(masks, switch_threshold=0.83)
        self.assertAlmostEqual(read_threshold(x), 0.83, places=12)
        np.testing.assert_array_equal(to_chromosome(to_theta(x)), x)

    def test_template_keeps_the_stage5_network(self):
        x = stage5_chromosome()
        self.assertEqual(read_threshold(x), 0.8)
        np.testing.assert_array_equal(to_chromosome(to_theta(x), template=x), x)
        theta = to_theta(x)
        theta[:N_MASK_PARAMS] += 0.5
        theta[-1] = 0.7
        y = to_chromosome(theta, template=x)
        bias = layout()[0]["output.bias"][0]
        changed = set(np.flatnonzero(y != x).tolist())
        self.assertTrue(changed <= set(range(N_MASK_PARAMS)) | {bias})
        self.assertIn(bias, changed)
        self.assertAlmostEqual(read_threshold(y), 0.7, places=12)
        np.testing.assert_array_equal(read_offsets(y), read_offsets(x))

    def test_always_morph_reads_as_threshold_one(self):
        x = assemble(np.ones((4, 11, 11)))
        theta = to_theta(x)
        self.assertEqual(theta.shape, (N_MASK_PARAMS + 1,))
        self.assertEqual(theta[-1], 1.0)


class TestSearch(unittest.TestCase):
    def test_short_run_is_never_worse_and_scores_are_consistent(self):
        sim = BatchSim()
        x0 = assemble(np.random.default_rng(1).normal(1, 3, (4, 11, 11)), switch_threshold=0.8)
        result = cmaes_refine(x0, minutes=5, sim=sim, popsize=8, max_generations=3, log=lambda _: None)
        self.assertEqual(result.generations, 3)
        self.assertLessEqual(result.fitness, result.start_fitness)
        self.assertAlmostEqual(result.start_fitness, float(sim.fitness(x0[None])[0]), places=12)
        self.assertAlmostEqual(result.fitness, float(sim.fitness(result.x[None])[0]), places=12)
        # the log starts at generation 0 and never goes past the budget
        self.assertEqual(result.trace[0][2], 0)
        self.assertTrue(all(0 <= g <= 3 for _, _, g in result.trace))

    def test_keep_network_changes_only_forms_and_threshold(self):
        sim = BatchSim()
        x0 = stage5_chromosome()
        result = cmaes_refine(x0, minutes=5, sim=sim, popsize=8, max_generations=2, keep_network=True,
                              log=lambda _: None)
        self.assertLessEqual(result.fitness, result.start_fitness)
        self.assertAlmostEqual(result.fitness, float(sim.fitness(result.x[None])[0]), places=12)
        network = np.ones(len(x0), dtype=bool)                 # everything but forms and threshold
        network[:N_MASK_PARAMS] = False
        network[layout()[0]["output.bias"][0]] = False
        np.testing.assert_array_equal(result.x[network], x0[network])


if __name__ == "__main__":
    unittest.main()
