"""Select a measured configuration without reading any expected numerical result."""

import hashlib
import importlib.metadata
import json
import os
import subprocess
from pathlib import Path

from tools.fashion_parity import require, sha
from tools.runtime import ROOT, _verify_payload_file


def profile(case, device, dtype):
    records = json.loads((ROOT / "support/results.json").read_bytes())["training"]["records"]
    rows = [
        r for r in records if Path(r["source"]).stem == case and r["device"] == device and r["dtype"] == dtype
    ]
    require(rows, "Unknown example, device or precision")
    # Prefer the reproducible reset when independent rollouts are also in the table.
    if any(r.get("rollout") == "seeded" for r in rows):
        rows = [r for r in rows if r.get("rollout") == "seeded"]
    else:
        rows = [r for r in rows if "rollout" not in r]
    # The ModelV2 replay explicitly disables oneDNN in the CPU reference.
    if len(rows) > 1:
        rows = [r for r in rows if r.get("reference_onednn") is False]
    require(len(rows) == 1, "Ambiguous training profile")
    return rows[0]


def hashes():
    directory = Path(__file__).parent
    files = [
        *directory.glob("*.py"),
        *(directory.parent / n for n in ("runtime.py", "fashion_record.py", "fashion_parity.py")),
    ]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


def check_install(config):
    import jittor

    root = Path(os.environ["JITTOR_SOURCE_ROOT"]).resolve()
    git = ["git", "-C", str(root)]
    head = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(git + ["status", "--porcelain", "--untracked-files=no"])
    require(head == config["core_commit"] and not dirty, "Expected clean pinned Jittor")
    if Path(jittor.__file__).resolve().is_relative_to(root):
        return head
    distribution = importlib.metadata.distribution("jittor")
    require(
        Path(jittor.__file__).resolve() == Path(distribution.locate_file("jittor/__init__.py")).resolve(),
        "Unexpected Jittor installation",
    )
    files = {}
    for name in ("jittor", "jittor_utils"):
        base = Path(distribution.locate_file(name)).resolve()
        for path in base.rglob("*"):
            if path.is_file() and path.suffix in (
                ".py",
                ".pyi",
                ".cc",
                ".c",
                ".cu",
                ".h",
                ".hpp",
                ".cpp",
                ".cuh",
                ".inl",
            ):
                rel = path.relative_to(base)
                files[name + "/" + rel.as_posix()] = _verify_payload_file(root, name, rel, path)
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def copy_fixture(previous, destination, spec):
    """Reuse native inputs and initial weights, never previous model outputs."""
    import shutil

    info = json.loads((previous / "run.json").read_bytes())
    require(info["role"] == "torch" and info["spec"]["dtype"] == "float32", "Expected a native FP32 fixture")
    for key in ("case", "device", "digest", "ray_commit", "seed", "algo", "batch"):
        require(spec[key] == info["spec"][key], "Different fixture contract: " + key)
    files = ("weights.npz",) if spec["algo"] == "bc_ppo" else ("experience.json", "experience.npz")
    require(info["fixture"] == [sha(previous / name) for name in files], "Changed FP32 inputs")
    if "episodes_sha" in info:
        require(sha(previous / "episodes.pkl") == info["episodes_sha"], "Changed native episodes")
        files += ("episodes.pkl",)
    for name in files:
        shutil.copyfile(previous / name, destination / name)
