"""Compare two fingerprinted component runs from different GPU architectures."""
import argparse
import json
from pathlib import Path

import numpy as np

from .provenance import save_new, sha256


def compare(left, right):
    """Reject unmatched workloads, numerical failures and incompatible runtimes."""
    protocol = ("schema_version", "workload_sha256", "seed", "iterations", "warmup")
    if left.get("schema_version") != 2 or any(left[k] != right.get(k) for k in protocol):
        raise ValueError("Architecture runs have different benchmark protocols or inputs")
    software = ("torch", "cuda", "numpy", "tf32", "torch_threads")
    if any(left["environment"][k] != right["environment"][k] for k in software):
        raise ValueError("Architecture runs have different software or precision settings")
    def gpu_rows(report):
        rows = [r for r in report["records"] if r["device"].startswith("cuda")]
        if len({r["device"] for r in rows}) != 1:
            raise ValueError("Each architecture input must contain exactly one accelerator")
        indexed = {(r["precision"], r["batch"]): r for r in rows}
        if len(indexed) != len(rows):
            raise ValueError("Duplicate GPU measurement row")
        return indexed
    a, b = gpu_rows(left), gpu_rows(right)
    if a.keys() != b.keys():
        raise ValueError("Architecture runs have different precision or batch schedules")
    rows = []
    for key in sorted(a):
        aa, bb = a[key], b[key]
        gate = {"fp32": 1e-5, "fp64": 1e-10}[key[0]]
        for row in (aa, bb):
            errors = [row["max_abs_bmm"], row["max_abs_loop"]]
            if row["tolerance"] != gate or not np.all(np.isfinite(errors)) or min(errors) < 0 or max(errors) > gate:
                raise ValueError("At least one architecture failed the numerical gate")
        if aa["metrics"].keys() != bb["metrics"].keys():
            raise ValueError("Architecture runs have different timing boundaries")
        ratios = {}
        for label, metric in aa["metrics"].items():
            base, other = metric["median_ms"], bb["metrics"][label]["median_ms"]
            if not np.isfinite(base) or not np.isfinite(other) or min(base, other) <= 0:
                raise ValueError("Invalid timing result")
            ratios[label] = base/other
        rows.append(dict(precision=key[0], batch=key[1], left_device=aa["device_name"],
                         right_device=bb["device_name"], right_speedup=ratios))
    return {"scope": "matched protocols; architecture, host and clock differences may contribute",
            "workload_sha256": left["workload_sha256"], "left_hardware": left["hardware"],
            "right_hardware": right["hardware"], "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = compare(*(json.loads(p.read_text()) for p in (args.left, args.right)))
    report["input_sha256"] = [sha256(p) for p in (args.left, args.right)]
    save_new(args.out, report)


if __name__ == "__main__":
    main()
