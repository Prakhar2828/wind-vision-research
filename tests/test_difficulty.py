import math
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

import numpy as np

from windvision.difficulty import (
    column_folds,
    fit_difficulty,
)

from windvision.splits import (
    assert_parent_disjoint,
    require_exact_partition,
)

from windvision.metrics import gaussian_crps
from windvision.provenance import verify


class DifficultyTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.rng = np.random.default_rng(490610)

        cls.xyz = np.array([
            [0, y, z]
            for y in np.linspace(0, 100, 4)
            for z in np.linspace(1, 100, 10)
        ])

        cls.train = cls.rng.normal(
            size=(48, 40, 32)
        )

        cls.ids = np.arange(48)

        cls.model = fit_difficulty(
            cls.train,
            cls.xyz,
            cls.ids,
            cls.ids,
        )

    def test_four_folds(self):
        folds = column_folds(self.xyz)

        self.assertEqual(len(folds), 4)

        all_omitted = []

        for retained, omitted in folds:
            self.assertEqual(len(retained), 30)
            self.assertEqual(len(omitted), 10)
            self.assertEqual(
                np.intersect1d(retained, omitted).size,
                0,
            )

            all_omitted.extend(omitted)

        np.testing.assert_array_equal(
            np.sort(all_omitted),
            np.arange(40),
        )

    def test_bad_geometry_rejected(self):
        xyz = self.xyz.copy()
        xyz[0, 1] = 999

        with self.assertRaises(ValueError):
            column_folds(xyz)

    def test_training_identity_enforced(self):
        wrong = self.ids.copy()
        wrong[-1] = 1000

        with self.assertRaises(ValueError):
            fit_difficulty(
                self.train,
                self.xyz,
                wrong,
                self.ids,
            )

    def test_observation_only_interface(self):
        full = np.zeros((2, 100, 32))

        with self.assertRaises(ValueError):
            self.model.score(full)

    def test_nonfinite_rejection(self):
        tracks = self.train[:2].copy()
        tracks[0, 0, 0] = np.nan

        with self.assertRaises(ValueError):
            self.model.score(tracks)

    def test_training_normalization(self):
        scores = self.model.score(self.train)

        np.testing.assert_allclose(
            np.mean(scores ** 2),
            1.0,
            atol=1e-10,
        )

    def test_deterministic_fit(self):
        other = fit_difficulty(
            self.train,
            self.xyz,
            self.ids,
            self.ids,
        )

        np.testing.assert_allclose(
            self.model.transfer,
            other.transfer,
            atol=1e-12,
        )

    def test_batch_independence(self):
        a = self.model.score(self.train[:1])
        b = self.model.score(self.train[:5])

        np.testing.assert_allclose(
            a,
            b[:1],
            atol=1e-12,
        )

    def test_omitted_column_not_used_for_its_prediction(self):
        a = self.train[:1].copy()
        b = a.copy()

        omit = self.model.omitted[0]

        b[:, omit, :] += 100

        prediction_a = a - self.model.residuals(a)
        prediction_b = b - self.model.residuals(b)

        np.testing.assert_allclose(
            prediction_a[:, omit, :],
            prediction_b[:, omit, :],
            atol=1e-10,
        )

    def test_synthetic_difficulty_signal(self):
        rng = np.random.default_rng(490611)

        easy = rng.normal(size=(16, 40, 32))
        hard = easy * 3

        self.assertGreater(
            self.model.score(hard).mean(),
            self.model.score(easy).mean(),
        )

    def test_positive_finite_spread(self):
        self.assertTrue(
            np.isfinite(self.model.residual_sigma).all()
        )

        self.assertTrue(
            np.all(self.model.residual_sigma > 0)
        )


class SplitTests(unittest.TestCase):

    def test_disjoint(self):
        assert_parent_disjoint(
            training=[1, 2, 3],
            calibration=[4, 5],
            development=[6, 7],
        )

    def test_parent_overlap(self):
        with self.assertRaises(ValueError):
            assert_parent_disjoint(
                training=[1, 2],
                calibration=[2, 3],
            )

    def test_duplicate_ids(self):
        with self.assertRaises(ValueError):
            require_exact_partition(
                [1, 1, 2],
                [1, 2, 3],
            )

    def test_float_identity_rejected(self):
        with self.assertRaises(ValueError):
            require_exact_partition(
                [1.0, 2.0],
                [1, 2],
            )


class CRPSTests(unittest.TestCase):

    def test_known_answer(self):
        result = gaussian_crps(0, 0, 1)

        expected = (
            math.sqrt(2) - 1
        ) / math.sqrt(math.pi)

        self.assertAlmostEqual(
            float(result),
            expected,
            places=12,
        )

    def test_accurate_mean_preferred(self):
        self.assertLess(
            float(gaussian_crps(0, 0, 1)),
            float(gaussian_crps(0, 3, 1)),
        )

    def test_invalid_sigma(self):
        with self.assertRaises(ValueError):
            gaussian_crps(0, 0, 0)


class ContainmentTests(unittest.TestCase):

    def test_parent_traversal_rejected_before_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            fake = {
                "inputs": {
                    "bad": {
                        "source_path": "../outside",
                        "expected_sha256": "0" * 64,
                    }
                }
            }

            with patch(
                "windvision.provenance.catalog",
                return_value=fake,
            ), patch(
                "windvision.provenance.sha256"
            ) as digest:
                with self.assertRaises(ValueError):
                    verify(root, ["bad"])

                digest.assert_not_called()

    def test_absolute_path_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = {
                "inputs": {
                    "bad": {
                        "source_path": "/outside",
                        "expected_sha256": "0" * 64,
                    }
                }
            }

            with patch(
                "windvision.provenance.catalog",
                return_value=fake,
            ):
                with self.assertRaises(ValueError):
                    verify(tmp, ["bad"])


if __name__ == "__main__":
    unittest.main()
