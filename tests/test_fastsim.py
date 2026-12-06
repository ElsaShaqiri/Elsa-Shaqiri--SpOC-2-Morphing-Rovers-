"""The batched simulator must give exactly the official score, scenario by scenario.

Run:  python -m unittest tests.test_fastsim -v
(needs the official files: python scripts/fetch_challenge.py)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rovers.controller import assemble  # noqa: E402
from rovers.fastsim import BatchSim  # noqa: E402
from rovers.heading import quantize_offsets, wired_chromosome  # noqa: E402
from rovers.official import ROOT, run_scenario, scenarios  # noqa: E402

# A short route, a long one and one that crosses rough ground, on different maps
CHECKED = [0, 13, 28]


class TestBatchSim(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = BatchSim()
        rng = np.random.default_rng(0)
        cls.candidates = [assemble(rng.normal(1, 3, (4, 11, 11)), switch_threshold=0.8),
                          assemble(rng.normal(1, 3, (4, 11, 11)))]
        solution = ROOT / "results" / "solution.npy"
        if solution.exists():
            cls.candidates.append(np.load(solution))

    def test_matches_official_scenarios(self):
        scores = self.sim.run(np.stack(self.candidates))["fitness"]  # [P, 30]
        cases = scenarios()
        for p, x in enumerate(self.candidates):
            for k in CHECKED:
                with self.subTest(chromosome=p, scenario=cases[k]):
                    self.assertAlmostEqual(scores[p, k], run_scenario(x, *cases[k]), places=5)

    def test_batch_does_not_mix_chromosomes(self):
        together = self.sim.run(np.stack(self.candidates))["fitness"]
        for p, x in enumerate(self.candidates):
            np.testing.assert_array_equal(self.sim.run(x[None])["fitness"][0], together[p])


class TestHeadingOffsets(unittest.TestCase):
    """Stage 5: offsets simulated on the input == offsets wired into the network == official run."""

    @classmethod
    def setUpClass(cls):
        cls.sim = BatchSim()
        rng = np.random.default_rng(1)
        cls.masks = rng.normal(1, 3, (4, 11, 11))
        cls.offsets = quantize_offsets(rng.uniform(-0.4, 0.4, 30))   # up to about 23 degrees
        cls.straight = wired_chromosome(cls.masks, np.zeros(30), 0.8)
        cls.wired = wired_chromosome(cls.masks, cls.offsets, 0.8)

    def test_zero_offsets_change_nothing(self):
        plain = self.sim.run(self.straight[None])["fitness"]
        np.testing.assert_array_equal(self.sim.run(self.straight[None], offsets=np.zeros(30))["fitness"], plain)

    def test_simulated_offsets_drive_exactly_like_the_wired_network(self):
        # exact on every platform only because both round the angle to float32 before adding the offset
        simulated = self.sim.run(self.straight[None], offsets=self.offsets[None])["fitness"][0]
        np.testing.assert_array_equal(simulated, self.sim.run(self.wired[None])["fitness"][0])
        self.assertFalse(np.array_equal(simulated, self.sim.run(self.straight[None])["fitness"][0]))

    def test_wired_network_matches_official_bit_for_bit(self):
        scores = self.sim.run(self.wired[None])["fitness"][0]
        cases = scenarios()
        for k in CHECKED:
            with self.subTest(scenario=cases[k]):
                self.assertEqual(scores[k], run_scenario(self.wired, *cases[k]))


if __name__ == "__main__":
    unittest.main()
