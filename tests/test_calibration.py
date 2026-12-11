import unittest
import numpy as np

from windvision.calibration import fit_spread
from windvision.metrics import (
    probabilistic_scores,
    paired_improvement
)


class CalibrationTests(unittest.TestCase):

    def test_constant_calibration(self):
        difficulty = np.arange(20, dtype=float)
        errors = np.full((20, 2, 8), 2.0)
        sigma = np.ones(2)

        fitted = fit_spread(
            difficulty, errors, sigma, adaptive=False
        )

        self.assertEqual(fitted.slope, 0.0)

        np.testing.assert_allclose(
            fitted.multiplier(difficulty), 2.0
        )

    def test_adaptive_signal(self):
        difficulty = np.linspace(-1, 1, 100)

        z = (
            difficulty - difficulty.mean()
        ) / difficulty.std()

        errors = np.broadcast_to(
            np.exp(0.4 * z)[:, None, None],
            (100, 2, 8)
        )

        model = fit_spread(
            difficulty, errors,
            np.ones(2), adaptive=True
        )

        self.assertAlmostEqual(
            model.slope, 0.4, places=2
        )

    def test_wis_prefers_accurate_mean(self):
        truth = np.zeros((5, 2, 8))
        sigma = np.ones((1, 2, 1))

        good = probabilistic_scores(
            truth, truth, sigma
        )

        bad = probabilistic_scores(
            truth, truth + 4.0, sigma
        )

        self.assertTrue(
            np.all(good["field_wis"] < bad["field_wis"])
        )

        self.assertTrue(
            np.all(good["field_coverage95"] == 1.0)
        )

    def test_paired_improvement(self):
        result = paired_improvement(
            np.full(20, 2.0),
            np.full(20, 1.0)
        )

        self.assertEqual(result["improvement_percent"], 50.0)
        self.assertEqual(result["fields_improved"], 20)
        self.assertEqual(result["paired_95pct_ci"], [1.0, 1.0])

    def test_invalid_sigma(self):
        with self.assertRaises(ValueError):
            fit_spread(
                np.arange(5),
                np.ones((5, 2, 8)),
                np.zeros(2),
                adaptive=True
            )


if __name__ == "__main__":
    unittest.main()
