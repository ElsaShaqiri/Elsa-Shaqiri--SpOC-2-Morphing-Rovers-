"""The helpers that write the tables and figure names in results/.

Run:  python -m unittest tests.test_benchmarks -v
No simulation: the helpers get synthetic numbers or the summaries already in results/.
"""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "benchmarks" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plot_solution = _module("plot_solution")
compare_solutions = _module("compare_solutions")
plot_cmaes = _module("plot_cmaes")


class TestFigureSuffix(unittest.TestCase):
    def test_names(self):
        cases = {"solution.npy": "", "solution_cmaes.npy": "_cmaes", "solution_final.npy": "_final",
                 "my_rover.npy": "_my_rover"}
        for name, suffix in cases.items():
            with self.subTest(name):
                self.assertEqual(plot_solution.figure_suffix(Path("results") / name), suffix)


class TestScenarioComparison(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.s0 = rng.uniform(1.5, 3.0, 30)
        self.s1 = self.s0 - rng.uniform(-0.1, 0.4, 30)
        self.d0 = np.zeros(30)
        self.d1 = np.zeros(30)
        self.d0[[4, 9]] = 0.3        # two misses before ...
        self.d1[9] = 0.1             # ... one after
        self.text = compare_solutions.markdown(["Stage 3", "Final"], (self.s0, self.d0), (self.s1, self.d1))
        self.lines = self.text.splitlines()

    def test_summary_rows(self):
        self.assertEqual(self.lines[0], "| | Stage 3 | Final |")
        self.assertIn(f"| {self.s0.mean():.4f} | {self.s1.mean():.4f} |", self.lines[2])
        self.assertEqual(self.lines[3], "| samples reached | 28 / 30 | 29 / 30 |")
        better, worse = int((self.s1 < self.s0).sum()), int((self.s1 > self.s0).sum())
        self.assertEqual(self.lines[5], f"| scenarios better / worse than the other | {worse} / {better} "
                                        f"| {better} / {worse} |")

    def test_one_row_per_scenario_with_misses_marked(self):
        rows = [line for line in self.lines if line.startswith("| map ")]
        self.assertEqual(len(rows), 30)
        self.assertTrue(rows[0].startswith("| map 1, scenario 1 |"))
        self.assertTrue(rows[-1].startswith("| map 6, scenario 5 |"))
        self.assertEqual(sum(row.count("(missed)") for row in rows), 3)
        self.assertIn("(missed)", rows[4].split("|")[2])
        self.assertNotIn("(missed)", rows[4].split("|")[3])
        self.assertIn(f"| {self.s1[0] - self.s0[0]:+.4f} |", rows[0])


class TestSeedTable(unittest.TestCase):
    def test_committed_table_matches_the_summaries(self):
        seeds = ROOT / "results" / "cmaes_seeds"
        runs = sorted((plot_cmaes.load(p) for p in seeds.glob("*_summary.json")),
                      key=lambda r: r["parameters"]["seed"])
        main = plot_cmaes.load(ROOT / "results" / "solution_cmaes_summary.json")
        expected = (ROOT / "results" / "cmaes_seeds.md").read_text(encoding="utf-8")
        self.assertEqual(plot_cmaes.table(runs, main), expected)

    def test_table_without_a_main_run(self):
        run = {"parameters": {"seed": 5}, "generations": 10, "simulator_evaluations": 640,
               "search_seconds": 90.0, "fitness": 2.05, "morph_threshold": 1.1, "start_fitness": 2.06}
        text = plot_cmaes.table([run], None)
        self.assertIn("| seed 5 | 10 | 640 | 1.5 min | 2.0500 | 1.10 |", text)
        self.assertNotIn("main run", text)
        self.assertIn("the gain over stage 3 is 0.0100–0.0100", text)


if __name__ == "__main__":
    unittest.main()
