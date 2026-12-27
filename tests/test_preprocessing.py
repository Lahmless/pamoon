import unittest

import numpy as np

from src.config import SAMPLING_RATE
from src.preprocessing import preprocess_ecg, resample_to_fixed_length, zscore_normalize


def sine(hz, seconds=10):
    return np.sin(2 * np.pi * hz * np.arange(seconds * SAMPLING_RATE) / SAMPLING_RATE)


class PreprocessingTest(unittest.TestCase):
    def test_resample_changes_length_and_keeps_both_ends(self):
        out = resample_to_fixed_length([1.0, 5.0, 3.0], 400)
        self.assertEqual(400, len(out))
        self.assertAlmostEqual(1.0, out[0])
        self.assertAlmostEqual(3.0, out[-1])

    def test_resample_rejects_a_single_point(self):
        self.assertIsNone(resample_to_fixed_length([1.0], 400))

    def test_zscore_gives_mean_zero_and_std_one(self):
        out = zscore_normalize([1, 2, 3, 4, 10])
        self.assertAlmostEqual(0.0, float(out.mean()), places=5)
        self.assertAlmostEqual(1.0, float(out.std()), places=5)

    def test_zscore_of_flat_signal_is_finite(self):
        self.assertTrue(np.isfinite(zscore_normalize([7, 7, 7])).all())

    def test_bandpass_removes_baseline_drift_and_mains_noise_but_keeps_ecg_band(self):
        middle = slice(2 * SAMPLING_RATE, -2 * SAMPLING_RATE)
        power = {hz: float(np.std(preprocess_ecg(sine(hz))[middle])) for hz in (0.1, 10, 120)}
        self.assertGreater(power[10], 0.6)
        self.assertLess(power[0.1], 0.1)
        self.assertLess(power[120], 0.1)


if __name__ == "__main__":
    unittest.main()
