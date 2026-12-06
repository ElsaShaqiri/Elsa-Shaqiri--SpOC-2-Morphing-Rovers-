"""Stage 2 (Lloyd's algorithm on terrain patches): the properties the convergence proof relies on.

Run:  python -m unittest tests.test_stage2 -v
These tests use synthetic patches only, so they run in a few seconds.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rovers.masks import lloyd, make_windows  # noqa: E402

TOLERANCE = 1e-6  # float32 rounding in the cost


def synthetic_patches(seed: int, clusters: int = 6, per_cluster: int = 40) -> torch.Tensor:
    """Noisy copies of a few random 'terrain types' (more types than forms, so k < clusters)."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(1.0, 4.0, (clusters, 121))
    centres[:, 60] = np.abs(centres[:, 60]) + 0.5
    patches = np.concatenate([c + rng.normal(0, 1.5, (per_cluster, 121)) for c in centres])
    return torch.as_tensor(patches, dtype=torch.float32)


class TestLloydCostNeverIncreases(unittest.TestCase):
    """J(F) = mean 1/max_i V(F_i, T) must not increase from one iteration to the next."""

    def assert_monotone(self, history: list[float]) -> None:
        for before, after in zip(history, history[1:], strict=False):
            self.assertLessEqual(after, before + TOLERANCE, f"cost went up: {history}")

    def test_plain_assignment(self):
        for seed in range(3):
            # tol=-1 disables the early stop, so every one of the 6 iterations is checked
            result = lloyd(synthetic_patches(seed), 4, np.random.default_rng(seed), max_iter=6, steps=30, tol=-1)
            self.assert_monotone(result.history)
            self.assertLess(result.history[-1], result.history[0])  # and it actually improves

    def test_window_assignment(self):
        patches = synthetic_patches(7)
        owner = np.repeat(np.arange(8), len(patches) // 8)  # 8 "routes" of 30 consecutive patches
        window = torch.as_tensor(make_windows(owner, 5))
        for seed in range(3):
            result = lloyd(patches, 4, np.random.default_rng(seed), max_iter=6, steps=30, tol=-1, window=window)
            self.assert_monotone(result.history)

    def test_result_reports_its_own_history(self):
        result = lloyd(synthetic_patches(3), 4, np.random.default_rng(0), max_iter=5, steps=20)
        self.assertEqual(result.cost, result.history[-1])
        self.assertEqual(result.iterations, len(result.history) - 1)  # one cost logged per iteration
        self.assertAlmostEqual(float(result.usage.sum()), 1.0, places=9)
        self.assertTrue(np.all(np.diff(result.usage) <= 0))  # form 0 is the most used one


if __name__ == "__main__":
    unittest.main()
