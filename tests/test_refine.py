"""Stage 3 (Lloyd with the simulator in the loop): the guarantees stated in rovers/refine.py.

Run:  python -m unittest tests.test_refine -v
The simulator is replaced by a fake evaluator with a known fitness, so these tests take seconds.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rovers.chromosome import N_MASK_PARAMS  # noqa: E402
from rovers.controller import assemble  # noqa: E402
from rovers.masks import CENTRE, CENTRE_MIN, LOWER, UPPER, velocity  # noqa: E402
from rovers.refine import STEP_SIZES, refine, update_step  # noqa: E402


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


def weighted_time(form: np.ndarray, patches: np.ndarray, nu: np.ndarray) -> float:
    """sum_t nu_t / V(F, T_t): the time model the update minimises."""
    v = velocity(torch.as_tensor(form.reshape(1, -1), dtype=torch.float32), torch.as_tensor(patches))[:, 0]
    return float((torch.as_tensor(nu, dtype=torch.float32) / v).sum())


class TestUpdateStep(unittest.TestCase):
    """One Lloyd update from a simulation log: F_i* = argmin sum_{t: m_t = i} nu_t / V(F, T_t)."""

    def setUp(self):
        self.masks = start_masks(7)
        (_, self.patches, self.modes, self.nu), = fake_log(3, steps=120)
        self.modes[self.modes == 3] = 2     # form 3 is never used ...
        self.modes[:3] = 1                  # ... and form 1 only 3 times (fewer than 5)
        self.modes[3:][self.modes[3:] == 1] = 0
        self.target = update_step(self.masks, [(0.0, self.patches, self.modes, self.nu)], steps=60)

    def test_each_updated_form_drives_its_own_steps_faster(self):
        for i in (0, 2):
            chosen = self.modes == i
            before = weighted_time(self.masks[i], self.patches[chosen], self.nu[chosen])
            after = weighted_time(self.target[i], self.patches[chosen], self.nu[chosen])
            self.assertLess(after, before, f"form {i}")

    def test_forms_used_fewer_than_5_times_are_kept(self):
        np.testing.assert_array_equal(self.target[1], self.masks[1])
        np.testing.assert_array_equal(self.target[3], self.masks[3])

    def test_updated_forms_stay_inside_the_bounds(self):
        flat = self.target.reshape(4, -1)
        self.assertTrue(np.all(flat >= LOWER) and np.all(flat <= UPPER))
        self.assertTrue(np.all(flat[:, CENTRE] >= CENTRE_MIN))

    def test_the_input_masks_are_not_modified(self):
        np.testing.assert_array_equal(self.masks, start_masks(7))


if __name__ == "__main__":
    unittest.main()
