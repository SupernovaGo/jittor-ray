"""Compare a fixed, three-step training trajectory from two independent Ray runs."""

import argparse
import json
from pathlib import Path

import numpy as np

from tools.runtime import external_output, lock, payload_digest

from .common import hashes

ATOL, RTOL = 1e-6, 1e-5
REGRESSION = "train/examples/pytorch/torch_regression_example.py"
ENTRIES = {
    "mnist_pytorch": "tune/examples/mnist_pytorch.py",
    "tune_torch_regression_example": "train/examples/pytorch/tune_torch_regression_example.py",
    "custom_trainer": "air/examples/custom_trainer.py",
}
# Expected input, target, output and trainable parameter layouts.
LAYOUTS = {
    "mnist_pytorch": ((16, 1, 28, 28), (16,), (16, 10), {"conv1": (3, 1, 3, 3), "fc": (10, 192)}),
    "tune_torch_regression_example": ((4, 100), (4, 1), (4, 1), {"0": (1, 100), "2": (1, 1)}),
    "custom_trainer": ((3, 1), (3,), (3, 1), {"": (1, 1)}),
}


from tools.fashion_parity import require, sha


def parameters(case):
    shapes = {}
    for layer, shape in LAYOUTS[case][3].items():
        prefix = layer + "." if layer else ""
        shapes[prefix + "weight"] = shape
        shapes[prefix + "bias"] = shape[:1]
    return shapes


def schema(case):
    x, y, out, _ = LAYOUTS[case]
    shapes = {"input": x, "target": y, "output": out, "input_grad": x, "loss": ()}
    for name, shape in parameters(case).items():
        shapes["parameter." + name] = shapes["gradient." + name] = shape
        shapes["updated." + name] = shape
    return shapes


def contract(case, device):
    if device not in ("cpu", "cuda") or (case == "custom_trainer" and device != "cpu"):
        raise ValueError("Unsupported device selection")
    cfg = lock()
    names = [ENTRIES[case]] + ([REGRESSION] if case == "tune_torch_regression_example" else [])
    workers = 2 if case == "tune_torch_regression_example" else 1
    return dict(
        case=case,
        device=device,
        workers=workers,
        dtype="float32",
        seed=2026,
        steps=3,
        atol=ATOL,
        rtol=RTOL,
        ray_commit=cfg["commit"],
        version=cfg["version"],
        payload=payload_digest(cfg),
        sources={n: cfg["runtime_payload_sha256"][n] for n in names},
        measurement=hashes(),
    )


def validate_run(run, spec, backend):
    require(run["contract"] == spec and run["backend"] == backend, "Wrong run identity")
    require(
        run["core_commit"] == (lock()["core_commit"] if backend == "jittor" else None), "Wrong core revision"
    )
    require(run["python"] and run["torch_file"] and run["torch_version"], "Missing runtime")
    ranks = run["ranks"]
    require(set(ranks) == {str(i) for i in range(spec["workers"])}, "Missing or extra rank")
    assigned = set()
    for rank, info in ranks.items():
        require(info["rank"] == int(rank) and info["world"] == spec["workers"], "Wrong rank")
        for key in ("python", "torch_file", "torch_version", "backend"):
            require(run[key] == info[key], "Worker mismatch: " + key)
        require(
            info["hardware"] and info["node"] and info["device"] == spec["device"], "Missing device identity"
        )
        require(info["fallback_delta"] == (0 if backend == "jittor" else None), "Backend fallback")
        gpu = info["gpu"]
        require(set(info["placement"]) == set(schema(spec["case"])), "Incomplete tensor placement")
        if spec["device"] == "cuda":
            require(
                gpu and gpu in info["visible"].split(",") and (info["node"], gpu) not in assigned,
                "Missing or repeated GPU",
            )
            expected = "cuda:" + str(info["visible"].split(",").index(gpu))
            assigned.add((info["node"], gpu))
        else:
            require(not gpu and not info["visible"], "CPU run exposed a GPU")
            expected = "cpu"
        require(set(info["placement"].values()) == {expected}, "Misplaced tensor")


def validate_tensors(case, tensors):
    shapes = schema(case)
    require(set(tensors) == set(shapes), f"Missing or extra tensors: {set(tensors) ^ set(shapes)}")
    for name, shape in shapes.items():
        a = tensors[name]
        dtype = "int64" if name == "target" and case == "mnist_pytorch" else "float32"
        require(a.shape == shape and a.dtype == dtype, f"Wrong shape or dtype: {name}")
        require(np.isfinite(a).all(), f"Non-finite: {name}")
    require(np.any(tensors["input_grad"]), "Empty input gradient signal")
    require(any(np.any(tensors["gradient." + k]) for k in parameters(case)), "Empty model gradients")


def compare_rank(case, candidate, reference, step=0):
    for run in (candidate, reference):
        validate_tensors(case, run)
    results = {}
    for key in schema(case):
        a, b = candidate[key], reference[key]
        if key in ("input", "target") or (step == 0 and key.startswith("parameter.")):
            require(np.array_equal(a, b), "Fixture mismatch: " + key)
            continue
        delta = np.abs(a.astype("float64") - b)
        bad = delta > ATOL + RTOL * np.abs(b.astype("float64"))
        if key.startswith("gradient.") and np.any(b) and not np.any(a):
            raise ValueError("Silently zeroed gradient: " + key)
        index = int(delta.argmax())
        if bad.any():
            index = int(np.flatnonzero(bad)[0])
        results[key] = dict(
            max_abs=float(delta.max()),
            mismatches=int(bad.sum()),
            index=index,
            candidate=float(a.flat[index]),
            reference=float(b.flat[index]),
        )
    return results


def load_rank(root, rank, info, steps):
    path = root / f"rank-{rank}.npz"
    require(sha(path) == info["sha256"], "Tensor file changed")
    with np.load(path, allow_pickle=False) as arrays:
        require(
            set(arrays.files) == {f"{j}/{name}" for j in range(steps) for name in info["placement"]},
            "Incomplete trajectory",
        )
        return [{name: arrays[f"{j}/{name}"] for name in info["placement"]} for j in range(steps)]


def compare(candidate, reference, *, repeat=False):
    runs = [json.loads((root / "run.json").read_text()) for root in (candidate, reference)]
    a, b = runs
    config = a["contract"]
    case = config["case"]
    spec = contract(case, config["device"])
    for run, backend in zip(runs, ("torch" if repeat else "jittor", "torch")):
        validate_run(run, spec, backend)
    if repeat:
        require(
            candidate.resolve() != reference.resolve()
            and a["python"] == b["python"]
            and a["torch_file"] == b["torch_file"],
            "Require two runs of the same native Torch",
        )
    else:
        require(
            a["python"] != b["python"] and a["torch_file"] != b["torch_file"],
            "Independent interpreters and Torch implementations required",
        )
    details = {}
    first = None
    for rank in a["ranks"]:
        pair = [
            load_rank(root, rank, run["ranks"][rank], spec["steps"])
            for root, run in zip((candidate, reference), runs)
        ]
        details[rank] = {}
        for j, (ca, ref) in enumerate(zip(*pair)):
            for series in pair:
                require(
                    any(
                        not np.array_equal(series[j]["updated." + name], series[j]["parameter." + name])
                        for name in parameters(case)
                    ),
                    "No optimizer update",
                )
                if j:
                    for name in parameters(case):
                        require(
                            np.array_equal(series[j - 1]["updated." + name], series[j]["parameter." + name]),
                            "Step discontinuity: " + name,
                        )
            row = compare_rank(case, ca, ref, j)
            details[rank].update({str(j + 1) + "/" + k: v for k, v in row.items()})
        if case == "tune_torch_regression_example":
            for root, run in zip((candidate, reference), runs):
                resumed = json.loads((root / "resume/run.json").read_bytes())
                validate_run(resumed, dict(spec, steps=1), run["backend"])
                recovery = resumed["ranks"][rank]
                require(
                    recovery["resume"]["source_run"] == sha(root / "run.json")
                    and recovery["checkpoint_sha256"] == resumed["checkpoint_sha256"],
                    "Wrong checkpoint",
                )
                third = load_rank(root / "resume", rank, recovery, 1)[0]
                original = load_rank(root, rank, run["ranks"][rank], 3)[2]
                replay = compare_rank(case, third, original)
                require(not any(v["mismatches"] for v in replay.values()), "Resume differs from third step")
        if case == "tune_torch_regression_example" and rank == "0":
            x, y = (run["ranks"][rank]["validation_loss"] for run in runs)
            require(np.isfinite([x, y]).all(), "Invalid validation loss")
            details[rank]["validation_loss"] = dict(
                candidate=x,
                reference=y,
                max_abs=abs(x - y),
                mismatches=int(abs(x - y) > ATOL + RTOL * abs(y)),
            )
        if first is None:
            first = pair
        else:
            for now, original in (item for x, y in zip(pair, first) for item in zip(x, y)):
                for key in parameters(case):
                    for prefix in ("parameter.", "gradient.", "updated."):
                        name = prefix + key
                        require(
                            np.array_equal(now[name], original[name]),
                            f"Ranks disagree after reduction: {name}",
                        )
    failed = sum(t["mismatches"] for row in details.values() for t in row.values())
    return dict(
        kind="native-repeat" if repeat else "parity",
        contract=spec,
        first_step=not any(
            t["mismatches"]
            for row in details.values()
            for k, t in row.items()
            if k.startswith("1/") and not k.startswith("1/updated.")
        ),
        trajectory=not failed,
        status="failed" if failed else "passed",
        mismatches=failed,
        ranks=details,
        inputs=[sha(p / "run.json") for p in (candidate, reference)],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=external_output)
    parser.add_argument("--repeat", action="store_true", help="Check two native runs only")
    args = parser.parse_args()
    result = compare(args.candidate, args.reference, repeat=args.repeat)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["status"], result["mismatches"])
    raise SystemExit(int(result["status"] != "passed"))
