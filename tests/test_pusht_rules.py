import math
import unittest

import numpy as np

from arm_control.pusht_rules import OUTLINE, choose_push, fit_tee, rotation, silhouette_overlap


class PushRulesTests(unittest.TestCase):
    def test_calibrated_image_recovers_a_rotated_object_without_pose_seed(self):
        import cv2

        pose = (-.062, -.37, 2.04)
        px = .0005
        world = OUTLINE @ rotation(pose[2]).T + pose[:2]
        pixel = (world - (-.17, -.52)) / px
        img = np.zeros((600, 600, 3), dtype='uint8')
        cv2.fillPoly(img, [np.rint(pixel).astype('int32')], (230, 91, 30))

        def calibrated(x, y):
            return np.column_stack((x, y)) * px + (-.17, -.52)

        fitted = fit_tee(img, calibrated)
        self.assertLess(math.dist(fitted[:2], pose[:2]), .001)
        self.assertLess(abs(math.remainder(fitted[2] - pose[2], math.tau)), .012)
        self.assertGreater(silhouette_overlap(fitted, pose), .98)
        with self.assertRaises(ValueError):
            fit_tee(np.zeros_like(img), calibrated)

    def test_goal_and_observed_pose_determine_the_rule_action(self):
        pose = (0., -.405, .32)
        self.assertIsNone(choose_push(pose, pose))
        right = choose_push(pose, (.08, -.405, .32))
        left = choose_push(pose, (-.08, -.405, .32))
        self.assertNotEqual(right[0], left[0])
        self.assertNotEqual(choose_push(pose, (.08, -.405, .32), {right[0]})[0], right[0])
