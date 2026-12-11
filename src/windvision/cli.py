"""Local, explicit-input command line."""
import argparse
import json
from pathlib import Path

from .provenance import catalog, save_new, verify


def main():
    parser = argparse.ArgumentParser(prog="windvision")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("verify", "replay"):
        sub = commands.add_parser(name)
        sub.add_argument("--root", required=True, type=Path, help="Historical master directory")
        sub.add_argument("--out", type=Path, help="Create a new JSON result")
        if name == "verify":
            sub.add_argument("ids", nargs="+", choices=list(catalog()["inputs"]))
    args = parser.parse_args()
    if args.command == "verify":
        result = verify(args.root, args.ids)
    else:
        from .replay import replay
        result = replay(args.root)
    if args.out:
        save_new(args.out, result)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
