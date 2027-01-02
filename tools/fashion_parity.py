"""Compare the three independent recordings of a Ray Train FashionMNIST example."""
import hashlib
import json
from pathlib import Path

import numpy as np

from jittor_ray import fashion, vision
from jittor_ray.versions import CORE_COMMIT, RAY_COMMIT, RAY_VERSION

ATOL, RTOL = 1e-6, 1e-5
SOURCE = {
    "quickstart": "train/examples/pytorch/torch_quick_start.py",
    "classification": "train/examples/pytorch/torch_fashion_mnist_example.py",
}
RAW = {
    "train-images-idx3-ubyte": "c59f468a2f672dc815687fe0f83887768d799fd8a3f3276145d20f83aa44d888",
    "train-labels-idx1-ubyte": "bad3541b69d912435c50bb6ba87bec294ff4f6a2e1246121d8633921760443d9",
}


def parameters(example):
    layers = (0, 2, 4) if example == "quickstart" else (0, 3, 6)
    params = {}
    for layer, inputs, outputs in zip(layers, (784, 512, 512), (512, 512, 10)):
        params[f"linear_relu_stack.{layer}.weight"] = (outputs, inputs)
        params[f"linear_relu_stack.{layer}.bias"] = (outputs,)
    return params


def shapes(example):
    batch = 64 if example == "quickstart" else 16
    fields = {"input": (batch, 1, 28, 28), "target": (batch,), "output": (batch, 10),
              "input_grad": (batch, 1, 28, 28), "loss": ()}
    for prefix in ("parameter.", "gradient.", "updated."):
        fields.update({prefix + name: shape for name, shape in parameters(example).items()})
    return fields


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contract(device, example):
    require(device in ("cpu", "cuda"), "Unsupported device")
    require(example in SOURCE, "Unsupported example")
    src = SOURCE[example]
    workers = 4 if device == "cpu" and example == "quickstart" else 2
    return dict(example=example, device=device, workers=workers, dtype="float32", seed=2026,
                dropout=0.0 if example == "classification" else None,
                steps=3, atol=ATOL, rtol=RTOL, ray_commit=RAY_COMMIT, version=RAY_VERSION,
                sources={src: fashion.SOURCES[src]}, dataset=RAW,
                measurement={p.name: sha(p) for p in (
                    Path(fashion.__file__), Path(vision.__file__), Path(__file__),
                    Path(__file__).with_name("fashion_record.py"))})


def validate_run(run, spec, backend):
    require(run["contract"] == spec and run["backend"] == backend, "Run identity")
    require(run["core_commit"] == (CORE_COMMIT if backend == "jittor" else None), "Jittor revision")
    if backend == "torch":
        require(run["torch_version"].split("+")[0] == "2.11.0", "Expected native PyTorch 2.11.0")
    require(set(run["ranks"]) == {str(i) for i in range(spec["workers"])}, "Missing or extra rank")
    assigned = set()
    for rank, info in run["ranks"].items():
        require(info["rank"] == int(rank) and info["world"] == spec["workers"], "Rank identity")
        for key in ("python", "torch_file", "torch_version", "backend"):
            require(run[key] and run[key] == info[key], "Worker mismatch: " + key)
        require(info["hardware"] and info["device"] == spec["device"], "Hardware identity")
        require(info["fallback_delta"] == (0 if backend == "jittor" else None), "Backend fallback")
        visible, gpu = info["visible"], info["gpu"]
        expected = "cpu"
        if spec["device"] == "cuda":
            # Ray Train can expose every GPU in the placement group to each local worker.
            devices = visible.split(",")
            require(gpu and devices.count(gpu) == 1 and gpu not in assigned, "Unexpected CUDA assignment")
            expected = "cuda:" + str(devices.index(gpu))
            assigned.add(gpu)
        else:
            require(not visible and not gpu, "GPU visible in CPU run")
        require(info["placement"] == dict.fromkeys(shapes(spec["example"]), expected), "Incomplete tensor placement")


def validate_step(example, row, previous=None):
    fields = shapes(example)
    require(row.keys() == fields.keys(), "Incomplete tensor set")
    for name, shape in fields.items():
        a = row[name]
        dtype = "int64" if name == "target" else "float32"
        require(a.shape == shape and a.dtype == dtype, "Wrong shape or dtype: " + name)
        require(np.isfinite(a).all(), "Non-finite: " + name)
    require(np.any(row["input_grad"]), "Empty input gradient")
    require(any(np.any(row["gradient." + name]) for name in parameters(example)), "Empty model gradients")
    require(any(not np.array_equal(row["updated." + name], row["parameter." + name])
                for name in parameters(example)), "No optimizer update")
    if previous is not None:
        for name in parameters(example):
            require(np.array_equal(previous["updated." + name], row["parameter." + name]),
                    "Discontinuity: " + name)


def load_rank(root, rank, info, example):
    fields = shapes(example)
    path = root / f"rank-{rank}.npz"
    require(sha(path) == info["sha256"], "Recording changed")
    with np.load(path, allow_pickle=False) as data:
        require(set(data.files) == {f"{i}/{name}" for i in range(3) for name in fields},
                "Incomplete trajectory")
        rows = []
        for i in range(3):
            row = {name: data[f"{i}/{name}"] for name in fields}
            validate_step(example, row, rows[-1] if rows else None)
            rows.append(row)
        return rows


def compare_step(actual, reference, step, repeat=False):
    errors = {}
    peak = 0.0
    for key, ref in reference.items():
        value = actual[key]
        if key in ("input", "target") or (step == 1 and key.startswith("parameter.")):
            require(np.array_equal(value, ref), "Different fixture: " + key)
            continue
        delta = np.abs(value.astype(np.float64) - ref)
        peak = max(peak, float(delta.max()))
        bound = 0 if repeat else ATOL + RTOL * np.abs(ref.astype(np.float64))
        count = int(np.count_nonzero(delta > bound))
        lost = key.startswith("gradient.") and np.any(ref) and not np.any(value)
        if count or lost:
            errors[key] = {"count": count, "lost": bool(lost), "max_abs": float(delta.max())}
    return peak, errors


def compare(reference, repeat, candidate, output):
    roots = [Path(p).expanduser().resolve() for p in (reference, repeat, candidate)]
    require(len(set(roots)) == 3, "Three distinct recordings required")
    runs = [json.loads((p / "run.json").read_bytes()) for p in roots]
    example = runs[0]["contract"]["example"]
    spec = contract(runs[0]["contract"]["device"], example)
    for run, backend in zip(runs, ("torch", "torch", "jittor")):
        validate_run(run, spec, backend)
    for field in ("python", "torch_file"):
        require(runs[0][field] == runs[1][field] != runs[2][field], "Interpreter isolation")
    require(len({run["run_id"] for run in runs}) == 3, "Repeated recording")
    require(runs[0]["torch_version"] == runs[1]["torch_version"], "Reference versions differ")
    peaks = {"torch-repeat": [0.0] * 3, "jittor": [0.0] * 3}
    errors = []
    for rank in runs[0]["ranks"]:
        infos = [run["ranks"][rank] for run in runs]
        require(len({info["hardware"] for info in infos}) == 1, "Different hardware")
        baseline = load_rank(roots[0], rank, infos[0], example)
        for role, root, info in zip(peaks, roots[1:], infos[1:]):
            for i, obs in enumerate(load_rank(root, rank, info, example)):
                peak, issues = compare_step(obs, baseline[i], i + 1, repeat=role == "torch-repeat")
                peaks[role][i] = max(peak, peaks[role][i])
                for field, issue in issues.items():
                    errors.append(dict(role=role, rank=int(rank), step=i + 1, field=field, **issue))
    l2 = not any(e["role"] == "torch-repeat" or (e["step"] == 1 and
                 not e["field"].startswith("updated.")) for e in errors)
    report = dict(contract=spec, inputs=[sha(r / "run.json") for r in roots], max_abs=peaks,
                  l2=l2, l3=not errors, errors=errors)
    with Path(output).expanduser().open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2)
    print(f"{example} {spec['device']} L2={l2} L3={not errors} max_abs={peaks['jittor']}")
    return int(bool(errors))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "repeat", "candidate", "output"):
        parser.add_argument("--" + name, required=True)
    raise SystemExit(compare(**vars(parser.parse_args())))
