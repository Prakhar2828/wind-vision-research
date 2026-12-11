"""Optional PyTorch backend for the frozen phase-based conditional sampler."""
import math

import numpy as np


class TorchReconstructor:
    """Cache model buffers on one device. Keep inputs and outputs resident when requested.

    Observations are stored in FP64 for exact observed-track preservation. The precision
    setting controls residual arithmetic, including the analytical spread. Set
    mean_precision separately to retain FP64 mean arithmetic with FP32 residuals. Chunking
    bounds intermediate storage. Consume output blocks incrementally to bound output storage.
    """

    def __init__(self, predictor, interior, dc, multiplier, *, device="cpu", precision="float64",
                 mean_precision=None):
        import torch

        if mean_precision is None:
            mean_precision = precision
        if any(value not in ("float32", "float64") for value in (precision, mean_precision)):
            raise ValueError("Precision must be float32 or float64")
        n = predictor.n_time
        if (interior.ndim != 3 or interior.shape[:2] != (n // 2 - 1, len(predictor.withheld))
                or interior.shape[-1] == 0 or dc.shape != interior.shape[1:]
                or np.iscomplexobj(dc) or not np.isfinite(interior).all()
                or not np.isfinite(dc).all() or not math.isfinite(multiplier) or multiplier <= 0):
            raise ValueError("Invalid residual factors or calibration multiplier")
        self.torch = torch
        self.device = torch.device(device)
        self.real = getattr(torch, precision)
        self.mean_real = getattr(torch, mean_precision)
        mean_complex = torch.complex64 if mean_precision == "float32" else torch.complex128
        complex_type = torch.complex64 if precision == "float32" else torch.complex128

        def tensor(a, dtype):
            return torch.tensor(a, device=self.device, dtype=dtype)

        self.obs = tensor(predictor.observed, torch.long)
        self.hid = tensor(predictor.withheld, torch.long)
        self.profile = tensor(predictor.profile, self.mean_real)
        self.mean_obs = tensor(predictor.mean_obs, mean_complex)
        self.mean_missing = tensor(predictor.mean_missing, mean_complex)
        self.transfer = tensor(predictor.transfer, mean_complex)
        self.interior = tensor(interior, complex_type)
        self.dc = tensor(dc, self.real)
        self.n_time = n
        self.rank = dc.shape[1]
        self.multiplier = float(multiplier)
        # Sum real and imaginary energies separately, avoiding an unnecessary square root.
        variance = (self.dc.square().sum(1) + 2 * (
            self.interior.real.square() + self.interior.imag.square()).sum((0, 2))) / n
        if not bool(torch.all(torch.isfinite(variance) & (variance > 0))):
            raise ValueError("Invalid marginal variance at selected precision")
        self.sigma = variance.sqrt()

    @classmethod
    def from_portable(cls, model, **kwargs):
        return cls(model.predictor, model.interior, model.dc, model.multiplier, **kwargs)

    def observations(self, observed):
        """Validate at the host/device boundary. Pass the returned tensor to mean."""
        torch = self.torch
        value = torch.as_tensor(observed)
        if (value.is_complex() or value.ndim != 3 or len(value) == 0
                or value.shape[1:] != (len(self.obs), self.n_time)
                or not bool(torch.isfinite(value).all())):
            raise ValueError("Expected finite real field × observed sensor × time")
        return value.to(device=self.device, dtype=torch.float64)

    def mean(self, observed):
        """Reconstruct a prepared observation tensor, keeping the result resident."""
        torch = self.torch
        normalized = (observed.to(self.mean_real) - self.profile[self.obs, None]) / 49
        centered = torch.fft.rfft(normalized, norm="ortho").transpose(1, 2) - self.mean_obs
        spectrum = self.mean_missing + torch.einsum("fmo,bfo->bfm", self.transfer, centered)
        withheld = torch.fft.irfft(spectrum.transpose(1, 2), n=self.n_time, norm="ortho")
        out = observed.new_empty((len(observed), len(self.profile), self.n_time))
        out[:, self.obs] = observed
        out[:, self.hid] = (withheld * 49 + self.profile[self.hid, None]).to(out.dtype)
        return out

    def spread(self, *, calibrated=True):
        out = self.sigma.new_zeros(len(self.profile))
        out[self.hid] = self.sigma * (self.multiplier if calibrated else 1)
        return out

    def blocks(self, observed, mean, pairs, *, pair_chunk=4, calibrated=True,
               innovations=None, generator=None):
        """Yield (plus, minus) blocks of shape field × pair × sensor × time.

        Common innovations are resident tensors (complex interior and real DC).
        Their shapes are (field, pair, frequency, rank) and (field, pair, rank).
        Device RNG is used when innovations are omitted. Nyquist noise is zero.
        """
        torch = self.torch
        if type(pairs) is not int or pairs < 0 or type(pair_chunk) is not int or pair_chunk < 1:
            raise ValueError("Invalid pair count or chunk size")
        batch, frequencies = len(observed), len(self.interior)
        if innovations is not None:
            phase, dc = innovations
            if (phase.shape != (batch, pairs, frequencies, self.rank)
                    or dc.shape != (batch, pairs, self.rank)
                    or not phase.is_complex() or dc.is_complex()
                    or phase.device != mean.device or dc.device != mean.device):
                raise ValueError("Invalid resident innovations")
        scale = self.multiplier if calibrated else 1
        for start in range(0, pairs, pair_chunk):
            end = min(start + pair_chunk, pairs)
            size = end - start
            if innovations is None:
                angles = 2 * math.pi * torch.rand(
                    (batch, size, frequencies, self.rank), device=self.device,
                    dtype=self.real, generator=generator)
                phase_part = torch.polar(torch.ones_like(angles), angles)
                dc_part = math.sqrt(2) * torch.cos(2 * math.pi * torch.rand(
                    (batch, size, self.rank), device=self.device, dtype=self.real,
                    generator=generator))
            else:
                phase_part = phase[:, start:end].to(self.interior.dtype)
                dc_part = dc[:, start:end].to(self.real)
            spectral = torch.einsum("fmr,bpfr->bpmf", self.interior, phase_part)
            ft = spectral.new_zeros((batch, size, len(self.hid), frequencies + 2))
            ft[..., 1:-1] = spectral
            ft[..., 0] = dc_part @ self.dc.T
            delta = scale * torch.fft.irfft(ft, n=self.n_time, norm="ortho")
            plus = mean[:, None].expand(-1, size, -1, -1).clone()
            minus = plus.clone()
            plus[:, :, self.hid] += delta
            minus[:, :, self.hid] -= delta
            yield plus, minus
