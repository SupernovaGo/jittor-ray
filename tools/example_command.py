"""Print a Ray example command after checking the source file and arguments."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shlex

import l1_baseline
from runtime import ROOT, verify_sources
from support_matrix import tasks


def commands():
    lock = verify_sources()
    meta = json.loads((ROOT / "support/results.json").read_bytes())["l1_baseline"]
    table = l1_baseline.load(meta, lock, tasks(lock)[1:])
    hashes = {(r["source"], r["device"]): r["source_sha256"]
              for cells in table.values() for r in cells.values()}
    records = {}
    with (ROOT / "examples/arguments.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            source = row["source"]
            key = (source, row["device"])
            if key not in hashes:
                raise ValueError(f"Missing source evidence for {source}")
            if key in records:
                raise ValueError(f"Duplicate arguments for {key}")
            records[key] = (hashes[key], shlex.split(row["arguments"]), row["setup"])
    return records


def command(root, source, record):
    expected, args, _ = record
    path = root.resolve() / source
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Source differs from the recorded Ray example: {source}")
    return shlex.join(["python", str(path), *args])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ray-root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True,
                        help="Select the recorded arguments only. Configure hardware separately.")
    parser.add_argument("source", help="Path from examples/arguments.csv")
    args = parser.parse_args()
    record = commands().get((args.source, args.device))
    if record is None:
        parser.error("No recorded command for this example and device")
    if record[2]:
        print(f"# Additional setup: {record[2]} (see docs/upstream-guide.en.md)")
    print(command(args.ray_root, args.source, record))


if __name__ == "__main__":
    main()
