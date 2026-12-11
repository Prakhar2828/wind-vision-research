"""Low-capacity predictive spread calibration."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SpreadCalibration:
    intercept: float
    slope: float
    feature_mean: float
    feature_std: float

    def multiplier(self, difficulty):
        x = np.asarray(difficulty, dtype=np.float64)

        if not np.isfinite(x).all():
            raise ValueError("Invalid difficulty")

        z = np.clip(
            (x - self.feature_mean) / self.feature_std,
            -3.0, 3.0
        )

        return np.exp(self.intercept + self.slope * z)

    def predict_sigma(self, sigma, difficulty):
        sigma = np.asarray(sigma, dtype=np.float64)

        if sigma.ndim != 1 or np.any(sigma <= 0):
            raise ValueError("Invalid sensor uncertainty")

        if not np.isfinite(sigma).all():
            raise ValueError("Nonfinite sensor uncertainty")

        return (
            self.multiplier(difficulty)[:, None, None]
            * sigma[None, :, None]
        )


def fit_spread(difficulty, errors, sigma, adaptive):
    """Fit using calibration fields only.

    Both models minimize the same Gaussian marginal NLL.
    No validation or confirmation fields may enter this fit.
    """
    x = np.asarray(difficulty, dtype=np.float64)
    errors = np.asarray(errors, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)

    if errors.ndim != 3:
        raise ValueError("Expected field x sensor x time")

    if x.shape != (len(errors),):
        raise ValueError("Incorrect difficulty shape")

    if sigma.shape != (errors.shape[1],):
        raise ValueError("Incorrect uncertainty shape")

    if not all(np.isfinite(v).all() for v in (x, errors, sigma)):
        raise ValueError("Nonfinite calibration inputs")

    if np.any(sigma <= 0) or len(x) < 2:
        raise ValueError("Invalid calibration inputs")

    center = float(x.mean())
    spread = max(float(x.std()), 1e-12)
    z = np.clip((x - center) / spread, -3.0, 3.0)

    q = np.mean(
        (errors / sigma[None, :, None])**2,
        axis=(1, 2)
    )

    if q.mean() <= 0:
        raise ValueError("Degenerate calibration errors")

    # Fixed, bounded slope grid.
    # Zero is included, nesting the constant model.
    slopes = np.linspace(0.0, 1.0, 201) if adaptive else [0.0]

    best = None

    for b in slopes:
        a = 0.5 * np.log(
            np.mean(q * np.exp(-2.0 * b * z))
        )

        log_scale = a + b * z

        loss = np.mean(
            log_scale + 0.5 * q * np.exp(-2.0 * log_scale)
        )

        if best is None or loss < best[0]:
            best = (float(loss), float(a), float(b))

    return SpreadCalibration(
        intercept=best[1],
        slope=best[2],
        feature_mean=center,
        feature_std=spread
    )
