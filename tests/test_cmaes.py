"""Stage 4 (separable CMA-ES): parameter encoding and the never-worse guarantee.

Run:  python -m unittest tests.test_cmaes -v
(needs the official files: python scripts/fetch_challenge.py)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rovers.chromosome import N_MASK_PARAMS  # noqa: E402
from rovers.cmaes import cmaes_refine, read_threshold, to_chromosome, to_theta  # noqa: E402
from rovers.controller import assemble  # noqa: E402
from rovers.fastsim import BatchSim  # noqa: E402


class TestEncoding(unittest.TestCase):
    def test_threshold_round_trip(self):
        masks = np.random.default_rng(0).normal(1, 3, (4, 11, 11))
        x = assemble(masks, switch_threshold=0.83)
        self.assertAlmostEqual(read_threshold(x), 0.83, places=12)
        np.testing.assert_array_equal(to_chromosome(to_theta(x)), x)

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


if __name__ == "__main__":
    unittest.main()
