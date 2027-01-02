"""List or replay the pinned training slices. Each role runs in its own interpreter."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from tools.runtime import ROOT, verify_sources

from .common import profile

FASHION = {"fashion": "quickstart", "fashion_no_dropout": "classification"}


def runner(row):
    kind = row["profile"]
    if kind in FASHION:
        return "fashion"
    if kind in {"mnist", "regression", "linear"}:
        return "tune"
    if kind in {"bert", "lightning"}:
        return "train"
    if kind == "trial":
        return "trial"
    if row["source"].startswith("rllib/") and row["dtype"] in {"float32", "float64"}:
        return "rl"
    raise ValueError(f"No recording method for {kind}")


def catalog():
    training = json.loads((ROOT / "support/results.json").read_bytes())["training"]
    for row in training["records"]:
        if row["profile"] == "accelerate" or row["dtype"] == "float16":
            continue
        name = Path(row["source"]).stem
        if row != profile(name, row["device"], row["dtype"]):
            continue
        yield name, row, row.get("core_commit", training["core_commit"])


def commands(row, role, output, ray_source=None, data=None):
    name = Path(row["source"]).stem
    device, dtype = row["device"], row["dtype"]
    root = output / name / device / dtype
    tool = runner(row)
    if role == "compare":
        if tool == "fashion":
            return [
                [
                    "fashion_parity",
                    "--reference",
                    root / "torch",
                    "--repeat",
                    root / "torch-repeat",
                    "--candidate",
                    root / "jittor",
                    "--output",
                    root / "comparison.json",
                ]
            ]
        if tool == "rl":
            return [["training.rl_compare", root]]
        if tool == "trial":
            return [["training.trial", "compare", root]]
        return [
            [
                f"training.{tool}_compare",
                root / "torch-repeat",
                root / "torch",
                root / "repeat.json",
                "--repeat",
            ],
            [f"training.{tool}_compare", root / "jittor", root / "torch", root / "comparison.json"],
        ]
    backend = role.split("-")[0]
    common = ["--device", device, "--backend", backend, "--output", root / role]
    if tool == "fashion":
        return [["fashion_record", "--example", FASHION[row["profile"]], *common]]
    if tool in {"rl", "trial", "train"} and not ray_source:
        raise ValueError("Supply the pinned Ray checkout with --ray-source")
    if tool == "rl":
        options = [
            "training.rl_record",
            name,
            device,
            role,
            root,
            "--dtype",
            dtype,
            "--ray-source",
            ray_source,
        ]
        if role == "torch" and dtype == "float64":
            options.extend(["--fp32-reference", root.parent / "float32/torch"])
        return [options]
    if tool == "trial":
        return [["training.trial", role, root, "--dtype", dtype, "--ray-source", ray_source]]
    args = [f"training.{tool}_record", "--case", name, *common]
    if tool == "train":
        args.extend(["--ray-source", ray_source])
    if row["profile"] == "mnist":
        if not data:
            raise ValueError("Supply the MNIST training gzip files with --data")
        args.extend(["--data", data])
    return [args]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("list", "torch", "torch-repeat", "jittor", "compare"))
    parser.add_argument("example", nargs="?")
    parser.add_argument("device", nargs="?", choices=("cpu", "cuda"))
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ray-source", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    verify_sources()
    if args.role == "list":
        for name, row, core in catalog():
            if not args.example or args.example in name:
                print(name, row["device"], row["dtype"], runner(row), row["workers"], core)
        return
    if not (args.example and args.device and args.output):
        parser.error("Specify the example, device and --output")
    row = profile(args.example, args.device, args.dtype)
    root = args.output.expanduser().resolve()
    if root.is_relative_to(ROOT):
        parser.error("Choose a location outside this checkout")
    env = dict(
        os.environ,
        PYTHONHASHSEED="0",
        RAY_TRAIN_V2_ENABLED="0",
        RAY_USAGE_STATS_ENABLED="0",
        RAY_AIR_NEW_OUTPUT="0",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    if row["profile"] == "trial":
        env.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    if args.role != "compare":
        if args.device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        elif row.get("tf32") is False or row["profile"] in {"ppo_iterations", "appo"}:
            env["NVIDIA_TF32_OVERRIDE"] = "0"
        if args.role == "jittor":
            env.update(
                JITTOR_TORCH_SHIM="1",
                JT_BACKEND=args.device,
                JT_USE_CUDA=str(int(args.device == "cuda")),
                use_cuda=str(int(args.device == "cuda")),
            )
        elif env.get("JITTOR_TORCH_SHIM") == "1":
            parser.error("Run the reference in a separate native PyTorch environment")
    for module, *options in commands(row, args.role, root, args.ray_source, args.data):
        code = subprocess.run([sys.executable, "-m", "tools." + module, *options], env=env).returncode
        if code:
            raise SystemExit(code)


if __name__ == "__main__":
    main()
