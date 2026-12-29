import unittest

from arm_control.pusht_agent import Observation, Push, run_task


def frame(index, coverage, quality=0.0):
    return Observation(index, (250.0, 250.0, 0.8), coverage, quality)


class ScriptedBackend:
    def __init__(self, observations):
        self.frames = iter(observations)
        self.exclusions = []
        self.sent = []

    def observe(self):
        return next(self.frames)

    def plan(self, excluded_sides):
        self.exclusions.append(excluded_sides)
        for side in (2, 5, 7):
            if side not in excluded_sides:
                return Push(side, ((100.0, 200.0),), (120.0, 200.0))
        return None

    def execute(self, push):
        self.sent.append(push.side)


class PushTAgentTests(unittest.TestCase):
    def test_stale_success_reading_cannot_complete_or_trigger_another_push(self):
        backend = ScriptedBackend([frame(5, 0.2), frame(5, 1.0)])
        result = run_task(backend, max_pushes=3)
        self.assertEqual(result.reason, "stale_observation")
        self.assertFalse(result.success)
        self.assertEqual(result.final.coverage, 0.2)
        self.assertEqual(backend.sent, [2])

    def test_missing_initial_observation_never_dispatches(self):
        backend = ScriptedBackend([None])
        result = run_task(backend, max_pushes=3)
        self.assertEqual(result.reason, "invalid_observation")
        self.assertEqual(backend.sent, [])

    def test_no_progress_switches_contact_side_and_obeys_budget(self):
        backend = ScriptedBackend([frame(i, 0.2) for i in range(5)])
        result = run_task(backend, max_pushes=4)
        self.assertEqual(backend.sent, [2, 2, 5, 5])
        self.assertEqual(backend.exclusions[-1], frozenset({2}))
        self.assertEqual(result.reason, "no_progress")
        self.assertFalse(result.success)

    def test_deeparm_requires_unrounded_coverage_of_at_least_99_percent(self):
        backend = ScriptedBackend([frame(0, 0.98999), frame(1, 0.99)])
        result = run_task(backend, max_pushes=1)
        self.assertTrue(result.success)
        self.assertEqual(result.reason, "goal_reached")
        self.assertEqual(backend.sent, [2])
