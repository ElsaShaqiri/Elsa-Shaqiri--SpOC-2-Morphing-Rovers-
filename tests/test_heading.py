"""Stage 5 controller: per-scenario heading offsets wired into ESA's network.

Run:  python -m unittest tests.test_heading -v
(needs the official files: python scripts/fetch_challenge.py)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rovers.controller import assemble  # noqa: E402
from rovers.fastsim import BatchSim  # noqa: E402
from rovers.heading import (  # noqa: E402
    OFFSET_QUANTUM,
    quantize_offsets,
    read_offsets,
    read_threshold,
    scan_offsets,
    scenario_codes,
    wired_chromosome,
)
from rovers.official import load, run_scenario  # noqa: E402

RNG = np.random.default_rng(0)
MASKS = RNG.normal(1, 3, (4, 11, 11))


def random_offsets(seed: int) -> np.ndarray:
    return quantize_offsets(np.random.default_rng(seed).uniform(-1.4, 1.4, 30))


class TestScenarioCodes(unittest.TestCase):
    def test_every_scenario_has_its_own_code(self):
        codes = np.sort(scenario_codes())
        self.assertEqual(len(codes), 30)
        self.assertGreater(float(np.diff(codes).min()), 0.002)  # the staircase can tell them apart

    def test_quantized_offsets_are_on_the_grid(self):
        q = quantize_offsets(np.linspace(-1.5, 1.5, 101))
        steps = q / np.pi / OFFSET_QUANTUM
        np.testing.assert_allclose(steps, np.round(steps), rtol=0, atol=1e-9)  # whole steps (up to / pi)
        np.testing.assert_array_equal(quantize_offsets(q), q)  # rounding twice changes nothing


class TestWiredNetwork(unittest.TestCase):
    def test_latch_stores_each_scenarios_offset_exactly(self):
        for seed in range(3):
            offsets = random_offsets(seed)
            x = wired_chromosome(MASKS, offsets, 0.8)
            np.testing.assert_array_equal(read_offsets(x), offsets)
            self.assertEqual(read_threshold(x), 0.8)

    def test_latch_holds_and_steering_adds_the_offset(self):
        mod = load()
        offsets = random_offsets(5)
        network = mod.Controller(wired_chromosome(MASKS, offsets, 0.8)[-(mod.NUM_NN_PARAMS + 7):])
        view = torch.zeros(89, 89)
        k = 17
        code = scenario_codes()[k]
        # step 0: efficiency 0, the scenario's code as the angle input
        state0 = torch.tensor([0, 0, code, 1, 0, 1, 0, 0, 0], dtype=torch.float32)
        _, _, latent = network(view, state0, torch.zeros(40))
        stored = float(latent[0, 2])
        # later steps: moving (efficiency > 0) at some other angle; the latch must not change
        for efficiency, angle in ((0.6, 0.05), (0.3, -0.1), (0.95, 0.0)):
            state = torch.tensor([efficiency, 0, angle, 0.5, 0, 1, 0, 0, 0], dtype=torch.float32)
            mode, steer, latent = network(view, state, latent)
            self.assertEqual(float(latent[0, 2]), stored)
            expected = np.clip(4 * (np.float32(angle) + offsets[k] / np.pi), -1, 1)
            self.assertAlmostEqual(float(steer[0]), expected, places=5)
            self.assertEqual(bool(mode[0] > 0), efficiency < 0.8)
        self.assertAlmostEqual(stored * np.pi, offsets[k], places=12)

    def test_zero_offsets_drive_like_stage_1(self):
        # offsets 0 + a threshold above 1 = straight pursuit + always morph, the stage-1 controller
        wired = wired_chromosome(MASKS, np.zeros(30), 1.5)
        plain = assemble(MASKS)
        for map_id, scenario_id in ((0, 0), (2, 3)):
            self.assertEqual(run_scenario(wired, map_id, scenario_id), run_scenario(plain, map_id, scenario_id))

    def test_within_bounds(self):
        lower, upper = (np.asarray(b) for b in load().udp.get_bounds())
        x = wired_chromosome(MASKS * 50, random_offsets(1), 0.7)
        self.assertTrue(np.all(x >= lower) and np.all(x <= upper))


class TestScanOffsets(unittest.TestCase):
    """Stage 5 on a coarse grid (5 + 5 offsets per scenario), to keep the test quick."""

    @classmethod
    def setUpClass(cls):
        cls.sim = BatchSim()
        cls.start = wired_chromosome(MASKS, np.zeros(30), 0.8)
        cls.result = scan_offsets(cls.sim, cls.start, coarse_deg=30.0, max_deg=60.0, fine_points=5, log=lambda _: None)

    def test_no_scenario_gets_worse(self):
        r = self.result
        np.testing.assert_array_equal(r.start, self.sim.run(self.start[None])["fitness"][0])
        self.assertTrue(np.all(r.scores <= r.start))
        self.assertLess(r.scores.mean(), r.start.mean())
        self.assertEqual(r.candidates, 10)

    def test_result_is_a_wired_network_with_those_offsets(self):
        r = self.result
        np.testing.assert_array_equal(read_offsets(r.x), r.offsets)
        np.testing.assert_array_equal(quantize_offsets(r.offsets), r.offsets)
        self.assertEqual(read_threshold(r.x), 0.8)
        np.testing.assert_array_equal(self.sim.run(r.x[None])["fitness"][0], r.scores)


if __name__ == "__main__":
    unittest.main()
