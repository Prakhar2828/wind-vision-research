import unittest
import numpy as np

from windvision.baselines import (
    idw_weights,
    direct_idw,
    observed_profile_idw
)


class BaselineTests(unittest.TestCase):

    def test_weights(self):
        xyz = np.column_stack([
            np.arange(6),
            np.zeros(6),
            np.ones(6)
        ])

        weights = idw_weights(
            xyz, np.arange(5), np.array([5])
        )

        np.testing.assert_allclose(weights.sum(axis=1), 1)
        self.assertEqual(np.count_nonzero(weights), 4)

        tracks = np.full((2, 5, 8), 12.0)

        np.testing.assert_allclose(
            direct_idw(tracks, weights), 12.0
        )

    def test_vertical_profile(self):
        xyz = np.array([
            [0, 0, 10],
            [1, 0, 10],
            [0, 0, 20],
            [1, 0, 20],
            [2, 0, 10],
            [2, 0, 20]
        ], dtype=float)

        observed = np.arange(4)
        withheld = np.array([4, 5])

        tracks = np.broadcast_to(
            np.array([10., 10., 20., 20.])[None, :, None],
            (2, 4, 8)
        )

        weights = idw_weights(xyz, observed, withheld)

        prediction = observed_profile_idw(
            tracks, xyz, observed, withheld, weights
        )

        np.testing.assert_allclose(prediction[:, 0], 10)
        np.testing.assert_allclose(prediction[:, 1], 20)


if __name__ == "__main__":
    unittest.main()
