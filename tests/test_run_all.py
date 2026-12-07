"""run_all.py: the stages are chained in order, each starting from the file the previous one wrote.

Run:  python -m unittest tests.test_run_all -v
Nothing is simulated: the tests read the plan and the summaries already in results/.
"""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("run_all", ROOT / "run_all.py")
run_all = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_all)


def option(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


class TestPlan(unittest.TestCase):
    def setUp(self):
        self.out = Path("some") / "folder"
        self.plan = run_all.steps(self.out, minutes=12.5)

    def test_stages_in_order(self):
        self.assertEqual([s[0] for s in self.plan], list(run_all.STAGES))
        self.assertEqual([s[2][0] for s in self.plan], ["solve.py", "improve.py", "final.py", "final.py", "final.py"])
        self.assertEqual([s[2][1] for s in self.plan[2:]], ["offsets", "cycle", "legs"])

    def test_each_stage_starts_from_the_previous_file(self):
        self.assertEqual(option(self.plan[0][2], "--out"), str(self.out))
        for before, after in zip(self.plan, self.plan[1:], strict=False):
            self.assertEqual(Path(option(after[2], "--init")), before[3])
            self.assertEqual(Path(option(after[2], "--out")), after[3])

    def test_everything_is_written_into_the_chosen_folder(self):
        for *_, written in self.plan:
            self.assertEqual(written.parent, self.out)

    def test_stage_4_gets_the_time_budget(self):
        self.assertEqual(option(self.plan[1][2], "--minutes"), "12.5")

    def test_the_scripts_exist(self):
        for *_, command, _ in self.plan:
            self.assertTrue((ROOT / command[0]).exists(), command[0])


class TestSummaries(unittest.TestCase):
    def test_fitness_of_the_committed_stages(self):
        results = ROOT / "results"
        expected = {"solution": 2.0628, "solution_cmaes": 2.0314, "solution_offsets": 1.8104,
                    "solution_cycle": 1.8098, "solution_legs": 1.6396}
        for name, value in expected.items():
            with self.subTest(name):
                self.assertAlmostEqual(run_all.fitness_of(results / f"{name}.npy"), value, places=4)

    def test_missing_summary(self):
        self.assertIsNone(run_all.fitness_of(ROOT / "results" / "does_not_exist.npy"))


if __name__ == "__main__":
    unittest.main()
