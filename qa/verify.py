"""Verify the pristine snapshot, package resources, historical receipts and local Markdown links."""
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files_on_disk():
    files = set()
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if relative.parts[0] == ".git":
            continue
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink: {relative}")
        if path.is_file():
            files.add(relative.as_posix())
    return files


def verify_docs(paths):
    for name in paths:
        if not name.endswith(".md"):
            continue
        doc = ROOT / name
        prose = re.sub(r"```.*?```", "", doc.read_text(), flags=re.S)
        for destination in re.findall(r"\]\(([^\s)]+)\)", prose):
            url = urlsplit(destination)
            if url.scheme or not url.path:
                continue
            target = (doc.parent / unquote(url.path)).resolve()
            if not target.is_relative_to(ROOT) or not target.exists():
                raise ValueError(f"Broken local link in {name}: {destination}")


def main():
    manifest = json.loads((ROOT / "RESEARCH_MANIFEST.json").read_text())
    entries = {row["path"]: row["sha256"] for row in manifest["files"]}
    if len(entries) != len(manifest["files"]):
        raise ValueError("Duplicate manifest entry")
    expected = entries | {"RESEARCH_MANIFEST.json": digest(ROOT / "RESEARCH_MANIFEST.json")}
    inventory = (ROOT / "SHA256SUMS").read_text().splitlines()
    if inventory != [f"{expected[name]}  {name}" for name in sorted(expected)]:
        raise ValueError("Checksum inventory differs from release manifest")
    actual = files_on_disk()
    if actual != set(expected) | {"SHA256SUMS"}:
        raise ValueError(f"Inventory mismatch: {sorted(actual ^ (set(expected) | {'SHA256SUMS'}))}")
    for name, value in expected.items():
        if digest(ROOT / name) != value:
            raise ValueError(f"Digest mismatch: {name}")
    wheel_path, = (ROOT / "artifacts/wheels").glob("*.whl")
    with ZipFile(wheel_path) as wheel:
        source = {name.removeprefix("src/") for name in entries if name.startswith("src/")}
        if source != {name for name in wheel.namelist() if name.startswith("windvision/")}:
            raise ValueError("Wheel package inventory differs from source")
        for name in source:
            if wheel.read(name) != (ROOT / "src" / name).read_bytes():
                raise ValueError(f"Wheel/source mismatch: {name}")
    release = ROOT / "experiments/historical/release/windvision-reviewed-internal-v6"
    records = json.loads((release / "release_manifest.json").read_text())["files"]
    for path in release.rglob("*"):
        if path.is_file() and path.name != "release_manifest.json":
            if records[path.relative_to(release).as_posix()]["sha256"] != digest(path):
                raise ValueError(f"Historical record mismatch: {path.name}")
    configurations = json.loads((ROOT / "configs/index.json").read_text())
    for experiment, config in configurations.items():
        path = config.get("frozen_configuration") or config["frozen_protocol"]
        pin = config.get("configuration_sha256") or config["protocol_sha256"]
        if entries.get(path) != pin or config["driver"] not in entries:
            raise ValueError(f"Experiment pin or driver mismatch: {experiment}")
    verify_docs(actual)
    print(f"Verified {len(actual)} snapshot files, {len(source)} wheel resources, historical receipts and local Markdown links.")


if __name__ == "__main__":
    main()
