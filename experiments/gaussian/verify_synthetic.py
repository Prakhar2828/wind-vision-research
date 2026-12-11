"""Replay the frozen synthetic experiment and check the distributed summary."""
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


REFERENCE_COUNT = 57
ABS_TOL = 1e-12
REL_TOL = 1e-12
EXPERIMENT_FILES = {
    "code_sha256": "synthetic.py",
    "protocol_sha256": "PROTOCOL_SYNTHETIC.md",
}


def differences(expected, actual, path="summary"):
    if isinstance(expected, dict) and isinstance(actual, dict):
        # The separate per-field diagnostic arrays are absent from the summary.
        keys = actual.keys() - ({"field_mse"} if "rmse_mps" in expected else set())
        if expected.keys() != keys:
            raise ValueError(f"{path}: missing or unexpected keys")
        for key, value in expected.items():
            yield from differences(value, actual[key], f"{path}.{key}")
    elif isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            raise ValueError(f"{path}: expected {len(expected)} entries, got {len(actual)}")
        for index, (reference, value) in enumerate(zip(expected, actual, strict=True)):
            yield from differences(reference, value, f"{path}[{index}]")
    elif type(expected) in (int, float) and type(actual) in (int, float):
        if not (math.isfinite(expected) and math.isfinite(actual)) or not math.isclose(
            expected, actual, abs_tol=ABS_TOL, rel_tol=REL_TOL
        ):
            raise ValueError(f"{path}: expected {expected!r}, got {actual!r}")
        yield abs(expected - actual)
    elif type(expected) is not type(actual) or expected != actual:
        raise ValueError(f"{path}: expected {expected!r}, got {actual!r}")


def main():
    root = Path(__file__).resolve().parent
    expected = json.loads((root / "expected_summary.json").read_text())
    temp_root = Path(tempfile.gettempdir()).resolve()
    if temp_root.is_relative_to(root):
        temp_root = root.parent

    with tempfile.TemporaryDirectory(prefix="wind-vision-replay-", dir=temp_root) as work:
        scratch = Path(work)
        for key, name in EXPERIMENT_FILES.items():
            copied = scratch / name
            shutil.copyfile(root / name, copied)
            if sha256(copied.read_bytes()).hexdigest() != expected[key]:
                raise ValueError(f"Frozen input digest mismatch: {name}")
        output = scratch / "replay.json"
        subprocess.run(
            [sys.executable, "-I", "-B", "synthetic.py", "--out", str(output)],
            cwd=scratch, check=True,
        )
        delta = list(differences(expected, json.loads(output.read_text())))
        if len(delta) != REFERENCE_COUNT:
            raise ValueError(f"Expected {REFERENCE_COUNT} numerical checks, got {len(delta)}")
        print(
            f"PASS: {len(delta)}/{REFERENCE_COUNT} numerical values checked "
            f"(absolute and relative tolerances {ABS_TOL:g}, {REL_TOL:g}; "
            f"maximum absolute difference {max(delta):.3g})."
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Synthetic reproduction check failed: {exc}") from exc
