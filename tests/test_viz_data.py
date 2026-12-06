"""The 3D viewer's data (docs/3d/data.json): complete, and consistent with the rules of the challenge.

Run:  python -m unittest tests.test_viz_data -v
(no ESA files needed; regenerate the data with: python scripts/export_viz.py)
"""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "docs" / "3d" / "data.json"
MAX_STEP = 11.0      # MAX_VELOCITY * DELTA_TIME in ESA's simulator (pixels per step)
MAX_STEPS = 500      # MAX_TIME / DELTA_TIME
ROUNDING = 0.15      # positions are stored to 0.1 px


class TestVizData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(DATA.read_text(encoding="utf-8"))

    def test_six_maps_and_thirty_sites(self):
        d = self.data
        self.assertEqual(len(d["maps"]), 6)
        self.assertEqual(len(d["scenarios"]), 30)
        self.assertEqual({s["map"] for s in d["scenarios"]}, set(range(6)))
        self.assertTrue(d["mapBase"].startswith("https://raw.githubusercontent.com/esa/SpOC2/"))  # loaded, not copied
        self.assertGreaterEqual(len(d["solutions"]), 1)

    def test_every_run_is_complete_and_physical(self):
        for sol in self.data["solutions"]:
            self.assertEqual(len(sol["runs"]), 30)
            self.assertEqual([len(f) for f in sol["forms"]], [121] * 4)
            for run, site in zip(sol["runs"], self.data["scenarios"], strict=True):
                n = len(run["x"])
                self.assertTrue(2 <= n <= MAX_STEPS + 1)
                for key in ("y", "heading", "form", "speed"):
                    self.assertEqual(len(run[key]), n, key)
                self.assertEqual([run["x"][0], run["y"][0]], site["start"])
                self.assertLessEqual(set(run["form"]), {0, 1, 2, 3})
                self.assertTrue(all(0 <= v <= 1 for v in run["speed"]))
                points = list(zip(run["x"], run["y"], strict=True))
                longest = max(math.dist(a, b) for a, b in zip(points[:-1], points[1:], strict=True))
                self.assertLessEqual(longest, MAX_STEP + ROUNDING)

    def test_reached_means_the_run_ended_at_the_sample(self):
        radius = self.data["sampleRadius"]
        for sol in self.data["solutions"]:
            for run, site in zip(sol["runs"], self.data["scenarios"], strict=True):
                left = math.dist((run["x"][-1], run["y"][-1]), site["goal"])
                if run["reached"]:
                    self.assertLessEqual(left, radius + ROUNDING)
                    self.assertLess(len(run["x"]), MAX_STEPS + 1)
                else:
                    self.assertGreater(left, radius - ROUNDING)
            self.assertEqual(sum(r["reached"] for r in sol["runs"]), sol["reached"])

    def test_score_is_the_mean_of_the_scenario_scores(self):
        for sol in self.data["solutions"]:
            mean = sum(r["fitness"] for r in sol["runs"]) / len(sol["runs"])
            self.assertAlmostEqual(mean, sol["fitness"], delta=1e-3)


if __name__ == "__main__":
    unittest.main()
