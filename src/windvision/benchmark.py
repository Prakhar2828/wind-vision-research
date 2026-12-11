"""Matched synthetic spectral mean benchmark. No research data required."""

import argparse
import json
import platform
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np


def partition(n, workers):
    """Return ordered, balanced, nonempty slices for contiguous field shards."""
    if not 1 <= workers <= n:
        raise ValueError("Require at least one field per worker")
    edges = [(i * n) // workers for i in range(workers + 1)]
    return [slice(a, b) for a, b in zip(edges, edges[1:])]


def numpy_mean(x, w):
    frequency = np.fft.rfft(x, norm="ortho")
    y = np.einsum("fmo,bof->bmf", w, frequency)
    return np.fft.irfft(y, n=x.shape[-1], norm="ortho")


def torch_mean(x, w):
    import torch
    frequency = torch.fft.rfft(x, norm="ortho")
    y = torch.einsum("fmo,bof->bmf", w, frequency)
    return torch.fft.irfft(y, n=x.shape[-1], norm="ortho")


def timing(fn, repeats):
    values = []
    for _ in range(repeats):
        t0 = perf_counter()
        fn()
        values.append((perf_counter() - t0) * 1e3)
    return dict(median_ms=float(np.median(values)), mean_ms=float(np.mean(values)),
                p95_ms=float(np.percentile(values, 95)))


def benchmark(backends, batches, warmup, repeats, precision, threads=1):
    if warmup < 0 or repeats < 2 or threads < 1 or not batches or min(batches) < 1:
        raise ValueError("Invalid benchmark dimensions")
    rng = np.random.default_rng(490925)
    x = rng.normal(size=(max(batches), 40, 256))
    w = (rng.normal(size=(129, 60, 40)) + 1j * rng.normal(size=(129, 60, 40))) / np.sqrt(80)
    dtype = np.float32 if precision == "fp32" else np.float64
    xc = x.astype(dtype)
    wc = w.astype(np.complex64 if dtype == np.float32 else np.complex128)
    tolerance = 1e-5 if dtype == np.float32 else 1e-10
    records = []
    metadata = {"platform": platform.platform(), "numpy": np.__version__,
                "python": platform.python_version(), "torch_threads": threads,
                "cpu_hint": platform.processor(), "devices": {}}
    for backend in backends:
        if backend == "numpy":
            run = numpy_mean
            copy_in = copy_out = sync = None
        else:
            import torch
            torch.set_num_threads(threads)
            torch.backends.cuda.matmul.allow_tf32 = False
            device = torch.device(backend)
            props = None
            if device.type == "cuda":
                props = torch.cuda.get_device_properties(device)
                metadata["devices"][backend] = dict(name=props.name, capability=[props.major, props.minor],
                                                    vram_bytes=props.total_memory)
            metadata.update(torch=str(torch.__version__), cuda=torch.version.cuda,
                            cuda_device_count=torch.cuda.device_count())
            run = torch_mean
            def copy_in(a):
                return torch.from_numpy(a).to(device)
            def copy_out(a):
                return a.cpu().numpy()
            def sync():
                if props is not None:
                    torch.cuda.synchronize(device)
        for n in batches:
            expected = numpy_mean(x[:n], w)
            t0 = perf_counter()
            if copy_in is None:
                a, b = xc[:n], wc
                result = run(a, b)
            else:
                a, b = copy_in(xc[:n]), copy_in(wc)
                result = copy_out(run(a, b))
                sync()
            first_ms = (perf_counter() - t0) * 1e3
            error = float(np.max(np.abs(result - expected)))
            if not np.isfinite(error) or error > tolerance:
                raise ValueError(f"{backend} batch {n} failed numerical gate: {error}")
            def resident():
                out = run(a, b)
                if sync is not None:
                    sync()
                return out
            for _ in range(warmup):
                resident()
            peak_before = peak = None
            if backend.startswith("cuda"):
                peak_before = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
            t = timing(resident, repeats)
            if peak_before is not None:
                peak = torch.cuda.max_memory_allocated(device)
            row = dict(backend=backend, batch=n, first_batch_ms=first_ms, max_error=error,
                       resident=t, fields_per_second=1000 * n / t["median_ms"],
                       peak_allocated_bytes=peak, incremental_peak_bytes=None if peak is None else peak - peak_before)
            if sync is not None:
                def end_to_end():
                    return copy_out(run(copy_in(xc[:n]), b))
                def upload():
                    copy_in(xc[:n])
                    sync()
                result_tensor = resident()
                row.update(end_to_end=timing(end_to_end, repeats), upload=timing(upload, repeats),
                           download=timing(lambda: copy_out(result_tensor), repeats))
            records.append(row)
    return dict(schema_version=1, workload="synthetic rFFT, complex spectral mean transfer, irFFT",
                includes_profile_or_ensemble=False, dimensions=[40, 60, 256], precision=precision,
                reference_max_abs_tolerance=tolerance, seed=490925, warmup=warmup, repeats=repeats,
                environment=metadata, records=records)


def sharded_mean(x, w, devices):
    """Concurrent field shards on distinct CUDA devices or local CPU workers."""
    devices = ["cuda:0" if name == "cuda" else name for name in devices]
    gpu_ids = [name for name in devices if name.startswith("cuda:")]
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("Each CUDA worker must have a unique device identifier")
    slices = partition(len(x), len(devices))
    def run(shard, device):
        if device == "numpy":
            return numpy_mean(x[shard], w)
        import torch
        xb = torch.from_numpy(x[shard]).to(device)
        wb = torch.from_numpy(w).to(device)
        return torch_mean(xb, wb).cpu().numpy()
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        return np.concatenate(list(pool.map(run, slices, devices)))


def scaling(devices, n, repeats, precision):
    """Strong and weak end-to-end scaling with timed setup and host collection."""
    if not devices or n < len(devices) or repeats < 2 or precision not in {"fp32", "fp64"}:
        raise ValueError("Invalid strong/weak scaling configuration")
    rng = np.random.default_rng(490925)
    width = len(devices)
    dtype = np.float32 if precision == "fp32" else np.float64
    x_reference = rng.normal(size=(n * width, 40, 256))
    # Use a separate seed stream so changing the accelerator count keeps weights fixed.
    weight_rng = np.random.default_rng(490926)
    shape = (129, 60, 40)
    w_reference = (weight_rng.normal(size=shape) + 1j*weight_rng.normal(size=shape)) / np.sqrt(80)
    x = x_reference.astype(dtype)
    w = w_reference.astype(np.complex64 if dtype == np.float32 else np.complex128)
    rows = []
    for count in range(1, width + 1):
        for mode, size in (("strong", n), ("weak", n * count)):
            if size < count:
                raise ValueError("Strong-scaling batch has fewer fields than devices")
            def run():
                return sharded_mean(x[:size], w, devices[:count])
            error = float(np.max(np.abs(run() - numpy_mean(x_reference[:size], w_reference))))
            if not np.isfinite(error) or error > (1e-5 if dtype == np.float32 else 1e-10):
                raise ValueError("Sharded spectral mean failed numerical gate")
            stats = timing(run, repeats)
            throughput = 1000 * size / stats["median_ms"]
            ref = next((r for r in rows if r["mode"] == mode), None)
            throughput_gain = 1.0 if ref is None else throughput / ref["fields_per_second"]
            latency_gain = 1.0 if ref is None else ref["median_ms"] / stats["median_ms"]
            rows.append(dict(mode=mode, fields=size, devices=devices[:count],
                             max_error=error, fields_per_second=throughput,
                             speedup=throughput_gain, throughput_gain=throughput_gain,
                             latency_speedup=latency_gain, efficiency=throughput_gain / count,
                             **stats))
    return rows


def main():
    from pathlib import Path
    from .provenance import save_new
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backends", nargs="+", default=["numpy", "cpu"])
    parser.add_argument("--batches", nargs="+", default=[1, 2, 4, 8, 16, 32, 64], type=int)
    parser.add_argument("--precision", choices=["fp32", "fp64"], default="fp64")
    parser.add_argument("--warmup", default=4, type=int)
    parser.add_argument("--repeats", default=16, type=int)
    parser.add_argument("--threads", default=1, type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--shard-devices", nargs="+", help="Ordered distinct CUDA devices or repeated numpy CPU workers")
    args = parser.parse_args()
    report = benchmark(args.backends, args.batches, args.warmup, args.repeats, args.precision, args.threads)
    if args.shard_devices:
        report["parallel_end_to_end"] = scaling(args.shard_devices, max(args.batches), args.repeats, args.precision)
    if args.out:
        save_new(args.out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
