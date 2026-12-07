"""Stage 3 (Lloyd with the simulator in the loop): the guarantees stated in rovers/refine.py.

Run:  python -m unittest tests.test_refine -v
The simulator is replaced by a fake evaluator with a known fitness, so these tests take seconds.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rovers.chromosome import N_MASK_PARAMS  # noqa: E402
from rovers.controller import assemble  # noqa: E402
from rovers.refine import STEP_SIZES, refine  # noqa: E402


def fake_log(seed: int, steps: int = 60) -> list[tuple]:
    """One scenario's log in the shape of ``record_scenario``: (score, patches, modes, nu)."""
    rng = np.random.default_rng(seed)
    patches = rng.normal(1.0, 4.0, (steps, 121)).astype(np.float32)
    patches[:, 60] = np.abs(patches[:, 60]) + 0.5
    return [(0.0, patches, rng.integers(0, 4, steps), rng.uniform(0.2, 1.0, steps))]


class FakeEvaluator:
    """Stands in for ``official.Evaluator``: fitness is a fixed, bumpy function of the masks."""

    def __init__(self):
        self.calls = 0

    @staticmethod
    def fitness(x: np.ndarray) -> float:
        masks = np.asarray(x)[:N_MASK_PARAMS]
        return float(2.0 + np.sin(masks.sum() / 50.0) + 1e-3 * np.abs(masks).mean())

    def record(self, x):
        return self.record_many([x])[0]

    def record_many(self, xs):
        self.calls += len(xs)
        return [(self.fitness(x), fake_log(self.calls)) for x in xs]


def start_masks(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    masks = rng.normal(0.0, 3.0, (4, 11, 11))
    masks[:, 5, 5] = np.abs(masks[:, 5, 5]) + 1.0
    return masks


class TestRefineIsMonotone(unittest.TestCase):
    def run_refine(self, seed: int, iterations: int = 5):
        evaluator = FakeEvaluator()
        result = refine(start_masks(seed), evaluator, iterations=iterations, steps=20, verbose=False)
        return result, evaluator

    def test_every_accepted_step_lowers_the_fitness(self):
        for seed in range(4):
            with self.subTest(seed=seed):
                result, _ = self.run_refine(seed)
                history = result.history
                self.assertTrue(all(b < a for a, b in zip(history, history[1:], strict=False)), history)
                self.assertEqual(len(result.timestamps), len(history))

    def test_never_worse_than_the_start(self):
        for seed in range(4):
            with self.subTest(seed=seed):
                result, _ = self.run_refine(seed)
                start = FakeEvaluator.fitness(assemble(start_masks(seed)))
                self.assertEqual(result.history[0], start)
                self.assertLessEqual(result.fitness, start)

    def test_the_reported_fitness_belongs_to_the_returned_masks(self):
        for seed in range(4):
            with self.subTest(seed=seed):
                result, _ = self.run_refine(seed)
                self.assertEqual(result.fitness, FakeEvaluator.fitness(assemble(result.masks)))
                self.assertEqual(result.fitness, result.history[-1])

    def test_one_batch_of_step_sizes_per_iteration(self):
        result, evaluator = self.run_refine(0, iterations=3)
        accepted = len(result.history) - 1
        tried = accepted + (1 if accepted < 3 else 0)   # the iteration that stopped it also ran
        self.assertEqual(evaluator.calls, 1 + tried * len(STEP_SIZES))


if __name__ == "__main__":
    unittest.main()
