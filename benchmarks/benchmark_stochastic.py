"""Synthetic observation-only benchmark. No project data or network access."""
import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

if __package__ in (None, "") and Path(__file__).with_name("stochastic.py").exists():
    from stochastic import TorchReconstructor
    from spectral import SpectralPredictor, marginal_sigma
else:
    from windvision.stochastic import TorchReconstructor
    from windvision.spectral import SpectralPredictor, marginal_sigma


def fixture(batch, pairs, n=256, sensors=100, observed=40):
    rng = np.random.default_rng(490701)
    hidden = sensors - observed
    f = n // 2 + 1

    def complex_noise(shape, scale):
        return scale * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))

    model = SpectralPredictor(
        np.arange(observed), np.arange(observed, sensors), np.linspace(8., 13., sensors),
        complex_noise((f, observed), .01), complex_noise((f, hidden), .01),
        complex_noise((f, hidden, observed), .02), n,
    )
    factors = complex_noise((f, sensors, sensors), .09)
    dc_factor = rng.normal(scale=.09, size=(sensors, sensors))
    interior, dc = model.effective_factors(factors, dc_factor)
    observations = rng.normal(model.profile[None, :observed, None], 1, (batch, observed, n))
    phase = np.exp(1j * rng.uniform(0, 2 * np.pi, (batch, pairs, f - 2, sensors)))
    dc_noise = np.sqrt(2) * np.cos(rng.uniform(0, 2 * np.pi, (batch, pairs, sensors)))
    return model, interior, dc, observations, phase, dc_noise


def reference(model, interior, dc, observations, phase, dc_noise, scale):
    mean = np.empty((len(observations), len(model.profile), model.n_time))
    mean[:, model.observed] = observations
    mean[:, model.withheld] = model.predict(observations)
    sigma = np.zeros(mean.shape[1])
    sigma[model.withheld] = marginal_sigma(interior, dc, model.n_time) * scale
    ft = np.zeros((*phase.shape[:2], len(model.withheld), model.n_time // 2 + 1), complex)
    ft[..., 1:-1] = np.einsum("fmr,bpfr->bpmf", interior, phase, optimize=True)
    ft[..., 0] = np.einsum("bpr,mr->bpm", dc_noise, dc)
    delta = scale * np.fft.irfft(ft, n=model.n_time, norm="ortho")
    members = np.repeat(mean[:, None], 2 * phase.shape[1], axis=1)
    members[:, :phase.shape[1], model.withheld] += delta
    members[:, phase.shape[1]:, model.withheld] -= delta
    return mean, sigma, members


def fidelity(members, hid):
    x = members[:, :, hid]
    centered = x - x.mean(-1, keepdims=True)
    variance = (centered**2).mean(-1)
    neighbor = (centered[:, :, 1:] * centered[:, :, :-1]).mean(-1)
    corr = neighbor / np.sqrt(variance[:, :, 1:] * variance[:, :, :-1])
    lag = (centered[..., 1:] * centered[..., :-1]).mean(-1) / variance
    power = np.abs(np.fft.rfft(centered, norm="ortho"))**2
    bins = np.array_split(np.arange(1, power.shape[-1]), 4)
    bands = np.stack([power[..., b].mean(-1) for b in bins])
    increment_variance = (np.diff(x, axis=2)**2).mean(-1)
    return variance, lag, corr, bands, increment_variance


def compare(actual, expected, model, observations, precision):
    mean, sigma, members = actual
    ref_mean, ref_sigma, ref_members = expected
    error = {}
    atol = 2e-5 if precision == "float32" else 2e-11
    diag_atol = 2e-4 if precision == "float32" else 2e-10
    tracked = [(label, a, b, atol) for label, a, b in zip(
        ("mean", "sigma", "members"), actual, expected)]
    for z in (1.6448536269514722, 1.959963984540054):
        for sign in (-1, 1):
            tracked.append((f"interval_{z}_{sign}", mean + sign*z*sigma[:, None],
                            ref_mean + sign*z*ref_sigma[:, None], atol))
    tracked.extend((label, a, b, diag_atol) for label, a, b in zip(
        ("variance", "lag1_acf", "adjacent_corr", "four_band_psd", "adjacent_increment_variance"),
        fidelity(members, model.withheld), fidelity(ref_members, model.withheld)))
    tracked.append(("antithetic_mean", members.mean(1), mean, 2e-12))
    for label, value, target, threshold in tracked:
        maximum = float(np.max(np.abs(value - target)))
        error[label] = {"max_abs": maximum, "limit": threshold,
                        "passed": bool(np.isfinite(maximum) and maximum <= threshold)}
    observed_members = members[:, :, model.observed]
    exact = (np.array_equal(mean[:, model.observed], observations)
             and np.array_equal(observed_members, np.broadcast_to(observations[:, None], observed_members.shape)))
    return {"exact_tracks": exact, "checks": error,
            "passed": exact and all(v["passed"] for v in error.values())}


def run(device, batch, pairs, chunk, precision, repeats, warmup):
    model, interior, dc, obs, phases, dc_noise = fixture(batch, pairs)
    scale = 1.125
    backend = TorchReconstructor(model, interior, dc, scale, device=device, precision=precision)
    resident = backend.observations(obs)
    common = tuple(torch.as_tensor(x, device=device) for x in (phases, dc_noise))
    cuda = device.startswith("cuda")
    sync = (lambda: torch.cuda.synchronize(device)) if cuda else (lambda: None)
    generator = torch.Generator(device=device).manual_seed(490702)

    def pipeline(observation_tensor, innovation=None, *, download=False):
        mean = backend.mean(observation_tensor)
        sigma = backend.spread()
        for plus, minus in backend.blocks(observation_tensor, mean, pairs, pair_chunk=chunk,
                                          innovations=innovation, generator=generator):
            if download:
                plus.cpu()
                minus.cpu()
        if download:
            mean.cpu()
            sigma.cpu()

    mean = backend.mean(resident)
    blocks = list(backend.blocks(resident, mean, pairs, pair_chunk=chunk, innovations=common))
    members = torch.cat([b[0] for b in blocks] + [b[1] for b in blocks], 1)
    check = compare((mean.cpu().numpy(), backend.spread().cpu().numpy(), members.cpu().numpy()),
                    reference(model, interior, dc, obs, phases, dc_noise, scale), model, obs, precision)
    if not check["passed"]:
        raise RuntimeError(f"Parity gate failed: {check}")
    # RNG is checked independently, since CPU and CUDA random streams can differ.
    for plus, minus in backend.blocks(resident, mean, pairs, pair_chunk=chunk, generator=generator):
        tracks = resident[:, None].expand(-1, plus.shape[1], -1, -1)
        if (not torch.isfinite(plus).all() or not torch.isfinite(minus).all()
                or not torch.equal(plus[:, :, backend.obs], tracks)
                or not torch.equal(minus[:, :, backend.obs], tracks)
                or not torch.allclose((plus + minus) / 2, mean[:, None], atol=2e-12, rtol=0)):
            raise RuntimeError("Native RNG invariant failed")
    del blocks, members, mean, plus, minus, tracks

    def timings(fn):
        for _ in range(warmup):
            fn()
        sync()
        if cuda:
            start_bytes = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        raw = []
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            sync()
            raw.append((time.perf_counter() - start) * 1000)
        median = float(np.median(raw))
        return {"raw_ms": raw, "median_ms": median, "fields_per_s": 1000*batch/median,
                "members_per_s": 2000*batch*pairs/median,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
                "additional_peak_bytes": torch.cuda.max_memory_allocated(device)-start_bytes if cuda else None}

    timing = {
        "common_resident": timings(lambda: pipeline(resident, common)),
        "native_resident": timings(lambda: pipeline(resident)),
        "native_stream_to_host": timings(lambda: pipeline(backend.observations(obs), download=True)),
    }
    digest = hashlib.sha256()
    for array in (model.observed, model.withheld, model.profile, model.mean_obs, model.mean_missing,
                  model.transfer, interior, dc, obs, phases, dc_noise, np.asarray(scale)):
        canonical = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
        digest.update(f"{canonical.shape}:{canonical.dtype.str}".encode())
        digest.update(canonical.tobytes())
    return {"batch": batch, "pairs": pairs, "pair_chunk": chunk, "precision": precision,
            "input_sha256": digest.hexdigest(), "validation": check, "native_rng_invariants": True,
            "timings": timing}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output file")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    cuda = args.device.startswith("cuda")
    warmup, repeats = (1, 2) if args.smoke else (3, 9)
    shapes = [(1, 2, 1)] if args.smoke else [(1, 4, 4), (4, 4, 4), (4, 16, 4), (4, 16, 16), (16, 4, 4)]
    rows = [run(args.device, *shape, precision, repeats, warmup)
            for precision in ("float32", "float64") for shape in shapes]
    hardware = None
    if cuda:
        hardware = {"device_count": torch.cuda.device_count(),
                    "device": torch.cuda.get_device_name(args.device),
                    "capability": torch.cuda.get_device_capability(args.device),
                    "total_memory": torch.cuda.get_device_properties(args.device).total_memory,
                    "driver": subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                        text=True).splitlines()}
    result = {"protocol": "stochastic-benchmark-v1", "device": args.device, "gpu": hardware,
              "host": platform.platform(), "cpu": platform.processor(),
              "python": platform.python_version(), "numpy": np.__version__,
              "torch": str(torch.__version__), "cuda": torch.version.cuda, "threads": 1,
              "tf32": False, "warmup": warmup, "repeats": repeats, "rows": rows}
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
