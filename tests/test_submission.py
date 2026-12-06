"""The submission file for optimize.esa.int: ESA's format, exact numbers, invalid vectors rejected.

Run:  python -m unittest tests.test_submission -v
"""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_submission", ROOT / "scripts" / "make_submission.py")
ms = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ms)


class TestSubmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = np.load(ROOT / "results" / "solution_offsets.npy")

    def test_esa_format_and_exact_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = ms.write_submission(self.x, Path(tmp) / "sub.json", "stage 5", "test")
            data = json.loads(path.read_text(encoding="utf-8"))
        self.assertIsInstance(data, list)
        self.assertEqual(len(data), 1)
        entry = data[0]
        self.assertEqual(set(entry), {"decisionVector", "problem", "challenge", "name", "description"})
        self.assertEqual(entry["challenge"], "spoc-2-morphing-rovers")
        self.assertEqual(entry["problem"], "morphing-rovers")
        self.assertEqual((entry["name"], entry["description"]), ("stage 5", "test"))
        self.assertTrue(all(isinstance(v, float) for v in entry["decisionVector"]))
        np.testing.assert_array_equal(np.array(entry["decisionVector"]), self.x)   # bit for bit

    def test_invalid_vectors_are_rejected(self):
        bad = {"too short": self.x[:-1]}
        for label, index, value in (("NaN", 0, np.nan), ("above the bound", 500, 1000.0),
                                    ("fractional activation choice", -1, 3.5)):
            v = self.x.copy()
            v[index] = value
            bad[label] = v
        for label, v in bad.items():
            with self.subTest(label), self.assertRaises(ValueError):
                ms.submission(v)


if __name__ == "__main__":
    unittest.main()
