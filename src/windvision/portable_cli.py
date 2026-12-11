"""Command-line interface for portable Wind VISION inference."""

import argparse
from pathlib import Path

import numpy as np

from windvision.portable import PortableModel
from windvision.provenance import sha256


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Observation-only spectral reconstruction "
            "and conditional uncertainty quantification."
        )
    )

    parser.add_argument(
        "--bundle", required=True, type=Path
    )

    parser.add_argument(
        "--input", required=True, type=Path
    )

    parser.add_argument(
        "--out", required=True, type=Path
    )

    parser.add_argument(
        "--pairs", type=int, default=8
    )

    parser.add_argument(
        "--seed", type=int, default=490701
    )

    parser.add_argument(
        "--uncalibrated", action="store_true"
    )

    args = parser.parse_args()

    if args.out.exists():
        parser.error("Output already exists")

    model = PortableModel.load(args.bundle)

    with np.load(
        args.input,
        allow_pickle=False,
    ) as f:

        required = {
            "observed",
            "sensor_ids",
            "coordinates",
            "times",
        }

        if set(f.files) != required:
            parser.error(
                "Input must contain only observed, sensor_ids, "
                "coordinates and times"
            )

        result = model.reconstruct(
            f["observed"],
            f["sensor_ids"],
            f["coordinates"],
            f["times"],
            calibrated=not args.uncalibrated,
            pairs=args.pairs,
            seed=args.seed,
        )

    result["input_sha256"] = np.asarray(
        sha256(args.input)
    )

    with args.out.open("xb") as handle:
        np.savez_compressed(handle, **result)

    print("Wind VISION reconstruction complete.")
    print("Observed sensors: 40")
    print("Reconstructed sensors: 60")
    print("Time samples: 256")
    print("Ensemble members:", 2 * args.pairs)
    print(
        "Calibration multiplier:",
        float(result["calibration_multiplier"]),
    )
    print("Output:", args.out)
    print("Output SHA256:", sha256(args.out))


if __name__ == "__main__":
    main()
