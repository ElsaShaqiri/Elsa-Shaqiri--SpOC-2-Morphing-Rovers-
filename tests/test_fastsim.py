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


if __name__ == "__main__":
    unittest.main()
