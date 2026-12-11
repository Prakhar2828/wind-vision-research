"""Component and vectorization benchmarks on matched synthetic inputs."""
import argparse
import hashlib
import shutil
import subprocess
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np


def stages(devices, batches=(1, 8, 64), repeats=12, warmup=4):
    import torch

    if not devices or not batches or min(batches) < 1 or repeats < 2 or warmup < 0:
        raise ValueError("Invalid benchmark configuration")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.default_rng(490925)
    x = rng.normal(size=(max(batches), 40, 256))
    w = (rng.normal(size=(129, 60, 40)) + 1j * rng.normal(size=(129, 60, 40))) / np.sqrt(80)
    workload_hash = hashlib.sha256(x.astype("<f8").tobytes() + w.astype("<c16").tobytes()).hexdigest()
    hardware = {}
    if any(name.startswith("cuda") for name in devices) and shutil.which("nvidia-smi"):
        rating = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total",
                                 "--format=csv,noheader"], capture_output=True, text=True,
                                check=False, timeout=10)
        if rating.returncode == 0:
            hardware["nvidia_smi"] = rating.stdout.strip().splitlines()
    records = []
    for name in devices:
        device = torch.device(name)
        if device.type == "cuda":
            props = torch.cuda.get_device_properties(device)
            hardware[name] = {"model": props.name, "compute_capability": [props.major, props.minor],
                              "vram_bytes": props.total_memory}
        def sync():
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        def time(fn, iterations):
            sync()
            start = perf_counter()
            for _ in range(iterations):
                result = fn()
                sync()
            return ((perf_counter() - start) * 1000 / iterations, result)
        for precision, dtype, cdtype, gate in (
            ("fp32", np.float32, np.complex64, 1e-5),
            ("fp64", np.float64, np.complex128, 1e-10),
        ):
            weights = torch.from_numpy(w.astype(cdtype)).to(device)
            for batch in batches:
                tracks_host = torch.from_numpy(x[:batch].astype(dtype))
                tracks = tracks_host.to(device)
                reference = np.fft.irfft(np.einsum("fmo,bof->bmf", w, np.fft.rfft(x[:batch], norm="ortho")),
                                        norm="ortho")
                def fft():
                    return torch.fft.rfft(tracks, norm="ortho")
                freq = fft()
                def transfer(spectrum):
                    return torch.bmm(weights, spectrum.permute(2, 1, 0)).permute(2, 1, 0)
                def transfer_loop():
                    return torch.stack([freq[:, :, k] @ weights[k].T for k in range(129)], dim=-1)
                def inverse(spectrum):
                    return torch.fft.irfft(spectrum, n=256, norm="ortho")
                transferred = transfer(freq)
                def resident():
                    return inverse(transfer(fft()))
                jobs = {
                    "rfft": fft,
                    "transfer_bmm": lambda: transfer(freq),
                    "transfer_loop": transfer_loop,
                    "irfft": lambda: inverse(transferred),
                    "device_resident": resident,
                }
                if device.type == "cuda":
                    jobs["host_to_device"] = lambda: tracks_host.to(device)
                    jobs["device_to_host"] = lambda: transferred_output.cpu()
                    jobs["end_to_end"] = lambda: inverse(transfer(
                        torch.fft.rfft(tracks_host.to(device), norm="ortho"))).cpu()
                transferred_output = resident()
                result = transferred_output.cpu().numpy()
                loop_result = inverse(transfer_loop()).cpu().numpy()
                errors = [float(np.max(np.abs(a - reference))) for a in (result, loop_result)]
                if not np.all(np.isfinite(errors)) or max(errors) > gate:
                    raise ValueError(f"Numerical parity gate failed on {name}/{precision}/{batch}: {errors}")
                metrics = {}
                if device.type == "cuda":
                    sync()
                    torch.cuda.reset_peak_memory_stats(device)
                    start_allocated = torch.cuda.memory_allocated(device)
                    resident()
                    sync()
                    peak = torch.cuda.max_memory_allocated(device)
                else:
                    start_allocated = peak = None
                for label, fn in jobs.items():
                    if warmup:
                        time(fn, warmup)
                    samples = [time(fn, 1)[0] for _ in range(repeats)]
                    metrics[label] = dict(median_ms=float(np.median(samples)),
                                          p95_ms=float(np.percentile(samples, 95)),
                                          samples_ms=samples)
                records.append(dict(device=name, device_name=(torch.cuda.get_device_name(device)
                    if device.type == "cuda" else platform.machine()), precision=precision, batch=batch, peak_allocated_bytes=peak,
                    resident_incremental_peak_bytes=None if peak is None else peak-start_allocated,
                    max_abs_bmm=errors[0], max_abs_loop=errors[1], tolerance=gate, metrics=metrics))
    return dict(schema_version=2, workload_sha256=workload_hash, hardware=hardware, environment=dict(torch=str(torch.__version__),
        cuda=torch.version.cuda, numpy=np.__version__, platform=platform.platform(),
        tf32=False, torch_threads=1), seed=490925, iterations=repeats, warmup=warmup, records=records)


def crossover(rows):
    """Summarize existing paired pilot rows. Timings remain scoped to that host."""
    indexed = {(r["batch"], r["backend"]): r for r in rows}
    batches = sorted({r["batch"] for r in rows})
    result = []
    for n in batches:
        cpu = indexed[n, "cpu"]["resident"]["median_ms"]
        gpu = indexed[n, "cuda:0"]
        resident = gpu["resident"]["median_ms"]
        e2e = gpu["end_to_end"]["median_ms"]
        result.append(dict(batch=n, torch_cpu_ms=cpu, gpu_resident_ms=resident, gpu_end_to_end_ms=e2e,
            resident_speedup=cpu/resident, end_to_end_speedup=cpu/e2e,
            resident_fields_s=1000*n/resident, end_to_end_fields_s=1000*n/e2e,
            peak_allocated_bytes=gpu["peak_allocated_bytes"],
            incremental_peak_bytes=gpu["incremental_peak_bytes"]))
    return result


def main():
    from .provenance import save_new, sha256
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", default=["cpu"])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8, 64])
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--pilot", type=Path, help="Summarize a previously measured T4 pilot")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.pilot:
        source = json.loads(args.pilot.read_text())["benchmark"]
        record = dict(source_sha256=sha256(args.pilot), records=crossover(source["records"]))
    else:
        record = stages(args.devices, args.batches, args.repeats)
    save_new(args.out, record)


if __name__ == "__main__":
    main()
