import unittest
from unittest.mock import patch

from arm_control.pusht_live import Choice, VisualSession
from arm_control.pusht_sim import Simulation


class VisualPushTests(unittest.TestCase):
    def test_one_caller_selected_push_has_separate_preview_and_execution(self):
        with VisualSession("rotation") as session, patch.object(
                Simulation, "plan", side_effect=AssertionError("automatic planning is not allowed")):
            original = session.observe()
            choice = Choice(side=1, fraction=0.5, angle=0.0, distance=20.0)
            trial = session.try_push(0, choice)
            self.assertTrue(trial["feasible"])
            self.assertEqual(session.observe(), original)
            executed = session.push(0, choice)
            self.assertEqual(executed["revision"], 1)
            self.assertNotEqual(executed["block"], original["block"])
            self.assertEqual(session.report()["pushes"], 1)
            self.assertEqual(session.report()["trials"], 1)
            with self.assertRaisesRegex(ValueError, "stale revision"):
                session.push(0, choice)
            self.assertEqual(session.report()["pushes"], 1)
