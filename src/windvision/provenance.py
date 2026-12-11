"""Verify named archive inputs without directory discovery or model deserialization."""
import hashlib
import json
import os
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile


def catalog():
    return json.loads(files("windvision").joinpath("inputs.json").read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root, ids):
    entries = catalog()["inputs"]
    root = Path(root).expanduser().resolve(strict=True)
    records = {}
    for key in dict.fromkeys(ids):
        entry = entries[key]
        relative = Path(entry["source_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid archive path in {key}")

        path = root / relative
        resolved = path.resolve(strict=True)

        if not resolved.is_relative_to(root):
            raise ValueError(f"Path outside approved root: {key}")

        if resolved != path:
            raise ValueError(f"Unexpected symlink in {key}")
        measured = sha256(path)
        if measured != entry["expected_sha256"]:
            raise ValueError(f"SHA-256 mismatch for {key}: {measured}")
        records[key] = {"source_path": entry["source_path"], "sha256": measured,
                        "bytes": path.stat().st_size}
    return records


def save_new(path, record):
    """Publish a complete local JSON record atomically, including on concurrent retries."""
    path = Path(path)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            json.dump(record, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(tmp_path, path)
        finally:
            tmp_path.unlink()
