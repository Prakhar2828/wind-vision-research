"""Observation-only wind reconstruction baselines."""
import numpy as np


def idw_weights(xyz, observed, withheld, k=4, power=2.0):
    xyz = np.asarray(xyz, dtype=np.float64)
    observed = np.asarray(observed)
    withheld = np.asarray(withheld)

    if not 1 <= k <= len(observed):
        raise ValueError("Invalid neighbor count")

    if np.intersect1d(observed, withheld).size:
        raise ValueError("Overlapping sensor partitions")

    distance = np.linalg.norm(
        xyz[withheld, None] - xyz[None, observed],
        axis=-1
    )

    nearest = np.argsort(distance, axis=1)[:, :k]
    dnear = np.take_along_axis(
        distance, nearest, axis=1
    )

    weights = np.maximum(dnear, 1e-6) ** (-power)
    weights /= weights.sum(axis=1, keepdims=True)

    matrix = np.zeros((len(withheld), len(observed)))
    np.put_along_axis(matrix, nearest, weights, axis=1)

    return matrix


def direct_idw(tracks, weights):
    return np.einsum(
        "mo,bot->bmt",
        weights,
        np.asarray(tracks, dtype=np.float64),
        optimize=True
    )


def observed_profile_idw(
    tracks, xyz, observed, withheld, weights
):
    """Per-field heightwise observed profile + full residuals."""

    tracks = np.asarray(tracks, dtype=np.float64)
    xyz = np.asarray(xyz, dtype=np.float64)

    heights, groups = np.unique(
        xyz[:, 2], return_inverse=True
    )

    obs_groups = groups[observed]
    hid_groups = groups[withheld]

    if tracks.ndim != 3 or tracks.shape[1] != len(observed):
        raise ValueError("Expected observed tracks only")

    if not np.isfinite(tracks).all():
        raise ValueError("Nonfinite observed values")

    profile = np.empty((len(tracks), len(heights)))

    for h in range(len(heights)):
        mask = obs_groups == h

        if not mask.any():
            raise ValueError("Height lacks observations")

        profile[:, h] = tracks[:, mask].mean(
            axis=(1, 2)
        )

    mean_obs = profile[:, obs_groups, None]
    mean_hid = profile[:, hid_groups, None]

    return mean_hid + direct_idw(
        tracks - mean_obs, weights
    )
