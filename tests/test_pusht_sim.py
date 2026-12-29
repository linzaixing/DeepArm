import unittest
from math import remainder, tau

from arm_control.pusht_agent import run_task
from arm_control.pusht_sim import Simulation


class PushTPhysicsTests(unittest.TestCase):
    def test_reaches_target_from_two_distinct_non_successful_poses(self):
        for scenario in ("translation", "rotation"):
            with self.subTest(scenario=scenario), Simulation(scenario) as sim:
                result = run_task(sim, max_pushes=12)
                self.assertLess(result.initial.coverage, 0.8)
                self.assertEqual(result.reason, "goal_reached", result)
                self.assertGreaterEqual(result.final.coverage, 0.99)
                self.assertGreater(sim.push_contacts, 0)
                self.assertGreater(len(result.steps), 0)
                self.assertFalse(sim.touching_block())
                if scenario == "rotation":
                    rotation = result.final.pose[2] - result.initial.pose[2]
                    self.assertGreater(abs(remainder(rotation, tau)), 0.25)
