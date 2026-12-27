import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ECG_Auth"))

from scripts.calibrate_threshold import recommend_threshold  # noqa: E402
from services.inference_service import robust_multibeat_similarity  # noqa: E402


class MultiBeatSimilarityTest(unittest.TestCase):
    def test_same_direction_is_one_regardless_of_scale(self):
        beats = np.tile([1.0, 2.0, 3.0], (6, 1))
        score, _ = robust_multibeat_similarity(beats, beats * 10)
        self.assertAlmostEqual(1.0, score, places=5)

    def test_orthogonal_beats_score_zero(self):
        score, _ = robust_multibeat_similarity(np.tile([1.0, 0.0], (6, 1)), np.tile([0.0, 1.0], (6, 1)))
        self.assertAlmostEqual(0.0, score, places=5)

    def test_few_noisy_beats_do_not_break_a_genuine_match(self):
        template = np.tile([1.0, 0.0], (10, 1))
        query = np.vstack([template[:8], [[0.0, 1.0], [0.0, 1.0]]])
        score, _ = robust_multibeat_similarity(template, query)
        self.assertAlmostEqual(1.0, score, places=5)

    def test_dimension_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            robust_multibeat_similarity(np.ones((3, 4)), np.ones((3, 5)))


class ThresholdCalibrationTest(unittest.TestCase):
    def test_separated_scores_use_the_midpoint(self):
        result = recommend_threshold([0.9, 0.95], [0.2, 0.5])
        self.assertTrue(result["separated"])
        self.assertAlmostEqual(0.7, result["threshold"])

    def test_overlapping_scores_balance_far_and_frr(self):
        result = recommend_threshold([0.9, 0.8, 0.3], [0.7, 0.2, 0.1])
        self.assertFalse(result["separated"])
        self.assertAlmostEqual(result["far_at_eer_like"], result["frr_at_eer_like"])

    def test_missing_genuine_or_impostor_gives_no_threshold(self):
        self.assertIsNone(recommend_threshold([], [0.1])["threshold"])
        self.assertIsNone(recommend_threshold([0.9], [])["threshold"])


if __name__ == "__main__":
    unittest.main()
