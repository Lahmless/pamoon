import unittest

import numpy as np

from src.evaluation import compute_eer, sample_verification_pairs


class VerificationTest(unittest.TestCase):
    def test_perfect_separation_has_zero_eer(self):
        *_, eer, _, auc = compute_eer([1, 1, 1, 0, 0, 0], [0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
        self.assertEqual((0.0, 1.0), (eer, auc))

    def test_one_swapped_pair_has_known_eer(self):
        # 본인 3개 중 1개가 타인 1개보다 낮다: FAR = FRR = 1/3
        *_, eer, _, _ = compute_eer([1, 1, 1, 0, 0, 0], [0.9, 0.8, 0.3, 0.7, 0.2, 0.1])
        self.assertAlmostEqual(1 / 3, eer)

    def test_pairs_compare_same_person_and_different_people(self):
        # 사람마다 서로 직각인 벡터라 본인 쌍은 1, 타인 쌍은 0이어야 한다.
        labels = np.repeat([0, 1, 2], 4)
        pos, neg, y_true, y_score = sample_verification_pairs(np.eye(3)[labels], labels, max_negative_pairs=50)
        self.assertTrue(np.allclose(pos, 1.0))
        self.assertTrue(np.allclose(neg, 0.0))
        self.assertEqual((12, 50), (len(pos), len(neg)))
        self.assertEqual(len(y_true), len(y_score))

    def test_person_with_one_beat_makes_no_genuine_pair(self):
        labels = np.array([0, 1, 1])
        pos, *_ = sample_verification_pairs(np.eye(2)[labels], labels, max_negative_pairs=5)
        self.assertEqual(2, len(pos))


if __name__ == "__main__":
    unittest.main()
