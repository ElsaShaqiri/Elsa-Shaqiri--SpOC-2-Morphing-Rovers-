"""Stage 7: multi-leg routes and per-scenario thresholds, simulated == wired == official.

Run:  python -m unittest tests.test_legs -v
(needs the official files: python scripts/fetch_challenge.py)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rovers.fastsim import BatchSim  # noqa: E402
from rovers.heading import quantize_offsets, wired_chromosome  # noqa: E402
from rovers.legs import DELAY, MAX_SWITCHES, quantize, read_legs, wired_legs  # noqa: E402
from rovers.official import run_scenario, scenarios  # noqa: E402

CHECKED = (0, 13, 27)   # scenarios also run with ESA's code (each takes a few seconds)


class TestLegs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = BatchSim()
        rng = np.random.default_rng(3)
        cls.masks = rng.normal(1, 3, (4, 11, 11))
        J = MAX_SWITCHES
        cls.L0 = quantize_offsets(rng.uniform(-0.3, 0.3, 30))
        cls.D = quantize_offsets(rng.uniform(-0.3, 0.3, (30, J)))
        cls.B = quantize(np.sort(rng.uniform(0.1, 0.9, (30, J)), axis=1)[:, ::-1])
        cls.thr = quantize(rng.uniform(0.5, 1.0, 30))
        cls.base = wired_chromosome(cls.masks, np.zeros(30), 0.5)
        cls.x = wired_legs(cls.masks, cls.L0, cls.D, cls.B, cls.thr)

    def simulate(self, L0, D, B, thr):
        return self.sim.run(self.base[None], legs=(L0[None], D[None], B[None]), thresholds=thr[None],
                            delay=DELAY)["fitness"][0]

    def test_one_leg_and_one_threshold_is_stage5(self):
        stage5 = self.sim.run(wired_chromosome(self.masks, self.L0, 0.8)[None])["fitness"][0]
        same = self.simulate(self.L0, np.zeros((30, 2)), self.B[:, :2], np.full(30, 0.8))
        np.testing.assert_array_equal(same, stage5)

    def test_parameters_are_stored_exactly(self):
        L0, D, B, thr = read_legs(self.x)
        for got, want in ((L0, self.L0), (D, self.D), (B, self.B), (thr, self.thr)):
            np.testing.assert_array_equal(got, want)

    def test_wired_network_drives_exactly_like_the_simulated_legs(self):
        wired = self.sim.run(self.x[None])["fitness"][0]
        np.testing.assert_array_equal(wired, self.simulate(self.L0, self.D, self.B, self.thr))
        # and the legs do change the routes
        self.assertFalse(np.array_equal(wired, self.simulate(self.L0, 0 * self.D, self.B, self.thr)))

    def test_switches_act_four_steps_late(self):
        on_time = self.sim.run(self.base[None], legs=(self.L0[None], self.D[None], self.B[None]),
                               thresholds=self.thr[None], delay=0)["fitness"][0]
        self.assertFalse(np.array_equal(on_time, self.sim.run(self.x[None])["fitness"][0]))

    def test_wired_network_matches_official_bit_for_bit(self):
        scores = self.sim.run(self.x[None])["fitness"][0]
        cases = scenarios()
        for k in CHECKED:
            with self.subTest(scenario=cases[k]):
                self.assertEqual(scores[k], run_scenario(self.x, *cases[k]))


if __name__ == "__main__":
    unittest.main()
