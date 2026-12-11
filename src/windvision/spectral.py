"""CPU implementation of Cells 24–26 with an observed-only inference boundary."""
from dataclasses import dataclass

import numpy as np


@dataclass
class SpectralPredictor:
    observed: np.ndarray
    withheld: np.ndarray
    profile: np.ndarray
    mean_obs: np.ndarray
    mean_missing: np.ndarray
    transfer: np.ndarray
    n_time: int

    def __post_init__(self):
        indices = np.concatenate([self.observed, self.withheld])
        if indices.dtype.kind not in "iu" or not np.array_equal(
            np.sort(indices), np.arange(len(self.profile))
        ):
            raise ValueError("Sensor indices must partition the grid")
        freq = self.n_time // 2 + 1
        if self.n_time < 4 or self.n_time % 2:
            raise ValueError("Historical spectrum requires an even time axis")
        if (self.mean_obs.shape != (freq, len(self.observed))
                or self.mean_missing.shape != (freq, len(self.withheld))
                or self.transfer.shape != (freq, len(self.withheld), len(self.observed))):
            raise ValueError("Incompatible spectral buffers")
        if not all(np.isfinite(a).all() for a in
                   (self.profile, self.transfer, self.mean_obs, self.mean_missing)):
            raise ValueError("Nonfinite predictor state")

    def centered_observations(self, observed):
        if observed.ndim != 3 or observed.shape[1:] != (len(self.observed), self.n_time):
            raise ValueError("Expected field × observed sensor × time")
        if not np.isfinite(observed).all():
            raise ValueError("Nonfinite observations")
        normalized = (observed.astype(np.float64) - self.profile[self.observed, None]) / 49.0
        ft = np.fft.rfft(normalized, axis=-1, norm="ortho").swapaxes(1, 2)
        return ft - self.mean_obs

    def predict(self, observed, adapter=None):
        centered = self.centered_observations(observed)
        ft = self.mean_missing + np.einsum("fmo,bfo->bfm", self.transfer, centered)
        if adapter is not None:
            left, right = adapter
            code = np.einsum("fro,bfo->bfr", right, centered)
            ft += np.einsum("fmr,bfr->bfm", left, code)
        residual = np.fft.irfft(ft.swapaxes(1, 2), n=self.n_time, norm="ortho")
        return residual * 49.0 + self.profile[self.withheld, None]

    def effective_factors(self, factor, dc_factor):
        interior = np.asarray(factor[1:-1], dtype=np.complex128)
        w = self.transfer.astype(np.complex128)
        if (factor.shape[:2] != (len(w), len(self.profile))
                or dc_factor.shape != factor.shape[1:]):
            raise ValueError("Phase factors do not match model geometry")
        effective = interior[:, self.withheld] - np.einsum(
            "fmo,for->fmr", w[1:-1], interior[:, self.observed])
        dc = dc_factor[self.withheld] - np.einsum("mo,or->mr", w[0].real, dc_factor[self.observed])
        return effective, dc


def marginal_sigma(interior, dc, n_time):
    """Cell 26 stationary factor variance in m/s, with the Nyquist bin fixed to zero."""
    power = (np.abs(interior) ** 2).sum(axis=(0, 2))
    variance = ((dc ** 2).sum(axis=1) + 2 * power) / n_time
    if not np.all(np.isfinite(variance) & (variance > 0)):
        raise ValueError("Invalid marginal variance")
    return np.sqrt(variance)


def ensemble(model, observed, interior, dc, dc_offset, rng, pairs=8):
    """One field, fixed-phase prior and antithetic Matheron-style correction (Cell 25)."""
    if pairs < 1 or observed.shape != (len(model.observed), model.n_time):
        raise ValueError("Invalid ensemble request")
    mean = model.predict(observed[None])[0]
    f, _, rank = interior.shape
    phases = rng.uniform(0, 2 * np.pi, size=(f, pairs, rank))
    ft = np.zeros((pairs, len(model.withheld), f + 2), dtype=np.complex128)
    ft[:, :, 1:-1] = np.einsum("fmr,fpr->pmf", interior, np.exp(1j * phases))
    dc_noise = np.sqrt(2) * np.cos(rng.uniform(0, 2 * np.pi, (pairs, rank)))
    ft[:, :, 0] = np.einsum("pr,mr->pm", dc_noise, dc) + dc_offset
    delta = np.fft.irfft(ft, n=model.n_time, norm="ortho")
    out = np.empty((2 * pairs, len(model.profile), model.n_time))
    out[:, model.observed] = observed
    out[:pairs, model.withheld] = mean + delta
    out[pairs:, model.withheld] = mean - delta
    return out
