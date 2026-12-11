"""Execute two repeatable thread settings on the unchanged v6 benchmark."""
import argparse
from hashlib import sha256
import json
import platform
from pathlib import Path

import torch
from windvision.provenance import save_new

HERE=Path(__file__).resolve().parent


def main():
    from benchmark_stochastic import run
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,choices=[1,4],required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke", action="store_true",
                   help="Verify the CPU helper on a small fixture without running the registered timing study")
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.smoke:
        for precision in ("float32", "float64"):
            row = run("cpu", 1, 2, 1, precision, 2, 1)
            if not row["validation"]["passed"] or not row["native_rng_invariants"]:
                raise RuntimeError(f"CPU smoke check failed for {precision}")
        save_new(args.out, {"scope": "CPU software smoke check", "device": "cpu",
                            "passed_precisions": ["float32", "float64"]})
        print("CPU software smoke check passed for float32 and float64.")
        return
    rows=[run("cpu",*shape,precision,9,3)
          for precision in ("float32","float64") for shape in ((1,4,4),(4,16,16))]
    report={"platform":platform.platform(),"machine":platform.machine(),"torch":str(torch.__version__),
            "threads":args.threads,"inter_op_threads":torch.get_num_interop_threads(),"rows":rows,
            "protocol_sha256":sha256((HERE/"PROTOCOL_CPU.md").read_bytes()).hexdigest()}
    save_new(args.out,report)
    for r in rows:
        print(args.threads,r["precision"],r["batch"],r["pairs"],
              *(round(t["median_ms"],4) for t in r["timings"].values()))

if __name__=="__main__":
    main()
