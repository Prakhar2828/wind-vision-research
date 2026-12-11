"""Observation-only spectral spatial cross-validation."""

from dataclasses import dataclass

import numpy as np

from .splits import require_exact_partition


RIDGE_FRACTION = 0.02
RIDGE_FLOOR = 1e-8
SIGMA_FLOOR = 1e-6
VELOCITY_SCALE = 49.0


def column_folds(xyz):
    """Return four folds using observed-coordinate ordering."""

    xyz = np.asarray(xyz, dtype=np.float64)

    if xyz.shape != (40, 3):
        raise ValueError("Expected exactly 40 observed coordinates")

    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite coordinates")

    if len(np.unique(xyz, axis=0)) != 40:
        raise ValueError("Duplicate observed coordinates")

    if len(np.unique(xyz[:, 0])) != 1:
        raise ValueError("Expected a constant longitudinal axis")

    positions, groups, counts = np.unique(
        xyz[:, 1],
        return_inverse=True,
        return_counts=True,
    )

    if len(positions) != 4 or not np.all(counts == 10):
        raise ValueError("Expected four lateral columns of ten sensors")

    heights = np.unique(xyz[:, 2])

    if len(heights) != 10:
        raise ValueError("Expected ten distinct sensor heights")

    folds = []

    for i in range(4):
        omitted = np.flatnonzero(groups == i)
        retained = np.flatnonzero(groups != i)

        np.testing.assert_array_equal(
            np.sort(xyz[omitted, 2]),
            heights,
        )

        folds.append((retained, omitted))

    return folds


def validate_tracks(tracks, n_time):
    tracks = np.asarray(tracks, dtype=np.float64)

    if tracks.ndim != 3 or tracks.shape[1:] != (40, n_time):
        raise ValueError(
            "Expected field x 40 observed sensors x time"
        )

    if len(tracks) == 0:
        raise ValueError("Empty observed-track batch")

    if not np.isfinite(tracks).all():
        raise ValueError("Nonfinite observations")

    return tracks


def coefficients(tracks):
    return np.fft.rfft(
        tracks / VELOCITY_SCALE,
        axis=-1,
        norm="ortho",
    ).transpose(0, 2, 1)


@dataclass(frozen=True)
class DifficultyEstimator:
    mean_fft: np.ndarray
    transfer: np.ndarray
    retained: np.ndarray
    omitted: np.ndarray
    residual_sigma: np.ndarray
    n_time: int

    def residuals(self, tracks):
        tracks = validate_tracks(tracks, self.n_time)

        ft = coefficients(tracks)
        centered = ft - self.mean_fft[None, :, :]

        predicted = np.empty_like(ft)

        for k in range(4):
            keep = self.retained[k]
            omit = self.omitted[k]

            predicted[:, :, omit] = (
                self.mean_fft[None, :, omit]
                + np.einsum(
                    "fmo,bfo->bfm",
                    self.transfer[k],
                    centered[:, :, keep],
                )
            )

        reconstructed = np.fft.irfft(
            predicted.transpose(0, 2, 1),
            n=self.n_time,
            axis=-1,
            norm="ortho",
        ) * VELOCITY_SCALE

        return tracks - reconstructed

    def score(self, tracks):
        residual = self.residuals(tracks)

        standardized = (
            residual / self.residual_sigma[None, :, None]
        )

        return np.sqrt(
            np.mean(standardized ** 2, axis=(1, 2))
        )


def fit_difficulty(
    tracks,
    xyz,
    parent_ids,
    approved_parent_ids,
):
    """Fit exclusively on an explicitly approved training partition."""

    ids = require_exact_partition(
        parent_ids,
        approved_parent_ids,
    )

    tracks = np.asarray(tracks)

    if tracks.ndim != 3:
        raise ValueError("Invalid training tracks")

    n_time = tracks.shape[-1]

    if n_time < 2:
        raise ValueError("Insufficient time samples")

    tracks = validate_tracks(tracks, n_time)

    if len(tracks) != len(ids) or len(ids) < 2:
        raise ValueError("Training identity/shape mismatch")

    folds = column_folds(xyz)

    ft = coefficients(tracks)
    mean = ft.mean(axis=0)
    centered = ft - mean[None, :, :]

    operators = []
    retained = []
    omitted = []

    for keep, omit in folds:
        x = centered[:, :, keep]
        y = centered[:, :, omit]

        Coo = np.einsum(
            "bfo,bfp->fop",
            x,
            x.conj(),
        ) / (len(tracks) - 1)

        Cmo = np.einsum(
            "bfm,bfo->fmo",
            y,
            x.conj(),
        ) / (len(tracks) - 1)

        Coo = 0.5 * (
            Coo + Coo.conj().swapaxes(-1, -2)
        )

        diag = np.diagonal(
            Coo,
            axis1=-2,
            axis2=-1,
        ).real.mean(axis=-1)

        ridge = RIDGE_FRACTION * diag + RIDGE_FLOOR

        matrix = (
            Coo
            + ridge[:, None, None] * np.eye(len(keep))
        )

        W = np.linalg.solve(
            matrix,
            Cmo.conj().swapaxes(-1, -2),
        ).conj().swapaxes(-1, -2)

        if not np.isfinite(W).all():
            raise ValueError("Nonfinite transfer operator")

        operators.append(W)
        retained.append(keep)
        omitted.append(omit)

    provisional = DifficultyEstimator(
        mean_fft=mean,
        transfer=np.stack(operators),
        retained=np.stack(retained),
        omitted=np.stack(omitted),
        residual_sigma=np.ones(40),
        n_time=n_time,
    )

    residual = provisional.residuals(tracks)

    sigma = np.maximum(
        np.sqrt(np.mean(residual ** 2, axis=(0, 2))),
        SIGMA_FLOOR,
    )

    return DifficultyEstimator(
        mean_fft=mean,
        transfer=provisional.transfer,
        retained=provisional.retained,
        omitted=provisional.omitted,
        residual_sigma=sigma,
        n_time=n_time,
    )
