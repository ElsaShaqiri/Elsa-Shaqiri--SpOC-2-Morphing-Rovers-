"""improve.py end to end: a tiny stage-4 run writes a valid solution and summary.

Run:  python -m unittest tests.test_improve -v
Two generations of 4 candidates from the stage-3 solution, then ESA's udp.fitness (about 30 s).
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def strict_json(text: str):
    """json.loads that refuses NaN and Infinity, which are not valid JSON."""
    def refuse(constant: str):
        raise ValueError(f"invalid JSON constant {constant}")
    return json.loads(text, parse_constant=refuse)


class TestImproveEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name) / "solution_tiny.npy"
        cls.proc = subprocess.run(
            [sys.executable, str(ROOT / "improve.py"), "--init", str(ROOT / "results" / "solution.npy"),
             "--out", str(cls.out), "--generations", "2", "--popsize", "4", "--seed", "3"],
            cwd=ROOT, capture_output=True, text=True, timeout=600)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_run_succeeds(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr[-2000:])

    def test_summary_is_strict_json_with_the_expected_fields(self):
        summary = strict_json(self.out.with_name("solution_tiny_summary.json").read_text())
        self.assertEqual(summary["generations"], 2)
        self.assertEqual(summary["simulator_evaluations"], 8)
        self.assertIsNone(summary["parameters"]["minutes"])        # no time limit: null, not Infinity
        self.assertEqual(summary["parameters"]["init"], "results/solution.npy")   # no local folder names
        self.assertTrue(math.isfinite(summary["fitness"]))

    def test_never_worse_than_the_start_and_verified(self):
        summary = strict_json(self.out.with_name("solution_tiny_summary.json").read_text())
        self.assertLessEqual(summary["fitness"], summary["start_fitness"] + 1e-4)
        self.assertIn(f"Verified with udp.fitness(x): {summary['fitness']:.4f}", self.proc.stdout)

    def test_solution_is_a_valid_vector(self):
        x = np.load(self.out)
        self.assertEqual(x.shape, (19133,))
        self.assertTrue(np.all(np.isfinite(x)))
        self.assertTrue(np.array_equal(x[-7:], np.round(x[-7:])))


if __name__ == "__main__":
    unittest.main()
