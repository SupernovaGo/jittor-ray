"""Data contract for paired three-step Ray Train runs."""

import argparse
import json
from pathlib import Path

import numpy as np

from tools.fashion_parity import ATOL, RTOL, require, sha
from tools.runtime import lock, payload_digest

from .common import hashes

SOURCES = {
    "transformers_torch_trainer_basic": (
        "transformers/transformers_torch_trainer_basic.py",
        "f0635269bbb82900931931ad76d20cb0bde466215a85f6f23912042c19e60650",
    ),
    "lightning_exp_tracking_tensorboard": (
        "experiment_tracking/lightning_exp_tracking_tensorboard.py",
        "dc16f87c1c08209be691cd00fd885e53b9b83f740ad9229da1943e31bd33126d",
    ),
}
HELPER = "39a852c5f5685f17c8d375c842aef911b9b7df8123a5b2b8c8fd2064b5457ca1"


def contract(case, device):
    cfg = lock()
    path, digest = SOURCES[case]
    name = "python/ray/train/examples/" + path
    require(name in cfg["examples"] and device in ("cpu", "cuda"), "Unknown selection")
    require(case != "lightning_exp_tracking_tensorboard" or device == "cpu", "Lightning selection is CPU")
    return dict(
        case=case,
        device=device,
        steps=3,
        workers=2,
        sources={},
        official=name,
        sha256=digest,
        helper=HELPER if case == "lightning_exp_tracking_tensorboard" else None,
        dtype="float32",
        seed=2026,
        atol=ATOL,
        rtol=RTOL,
        dropout=0 if case != "lightning_exp_tracking_tensorboard" else None,
        ray_commit=cfg["commit"],
        version=cfg["version"],
        payload=payload_digest(cfg),
        measurement=hashes(),
    )


def params(case):
    if case == "lightning_exp_tracking_tensorboard":
        return {"layer.weight": (1, 3), "layer.bias": (1,)}
    n = 5
    shapes = {
        "bert.embeddings.word_embeddings.weight": (11, 32),
        "bert.embeddings.position_embeddings.weight": (32, 32),
        "bert.embeddings.token_type_embeddings.weight": (2, 32),
    }
    layers = {"bert.embeddings.LayerNorm": (32,), "bert.pooler.dense": (32, 32), "classifier": (n, 32)}
    for layer, shape in {
        "attention.self.query": (32, 32),
        "attention.self.key": (32, 32),
        "attention.self.value": (32, 32),
        "attention.output.dense": (32, 32),
        "attention.output.LayerNorm": (32,),
        "intermediate.dense": (64, 32),
        "output.dense": (32, 64),
        "output.LayerNorm": (32,),
    }.items():
        layers["bert.encoder.layer.0." + layer] = shape
    for key, shape in layers.items():
        shapes[key + ".weight"] = shape
        shapes[key + ".bias"] = shape[:1]
    return shapes


def layout(case):
    if case == "lightning_exp_tracking_tensorboard":
        fields = dict(input=(8, 3), input_grad=(8, 3), labels=(8,), output=(8, 1))
    else:
        batch = (4, 16)
        fields = dict(input_ids=batch, attention_mask=batch, token_type_ids=batch, labels=(4,), output=(4, 5))
    fields["loss"] = ()
    for key, shape in params(case).items():
        for prefix in ("initial.", "gradient.", "updated."):
            fields[prefix + key] = shape
    return fields


INTS = ("labels", "input_ids", "attention_mask", "token_type_ids")


def check(case, rows):
    require(len(rows) == 3, "Expected three updates")
    fields = layout(case)
    for i, row in enumerate(rows):
        require(set(row) == set(fields), "Incomplete or unexpected fields")
        for name, shape in fields.items():
            a = row[name]
            require(
                a.shape == shape and a.dtype == ("int64" if name in INTS else "float32"),
                "Unexpected layout for " + name + ": " + str((a.shape, a.dtype)),
            )
            require(np.isfinite(a).all(), "Non-finite " + name)
        if case == "lightning_exp_tracking_tensorboard":
            require(np.any(row["input_grad"]), "Empty input gradient")
        else:
            require(np.any(row["gradient.bert.embeddings.word_embeddings.weight"]), "No embedding gradient")
        require(any(np.any(row["gradient." + k]) for k in params(case)), "Empty gradient")
        if i:
            for k in params(case):
                require(
                    np.array_equal(rows[i - 1]["updated." + k], row["initial." + k]),
                    "Step discontinuity " + k,
                )
        # The unmodified Accelerate example uses linear warmup from a zero learning rate.
        require(
            any(not np.array_equal(row["initial." + k], row["updated." + k]) for k in params(case)),
            "No update",
        )


def differences(case, a, b):
    for rows in (a, b):
        check(case, rows)
    result = {}
    for i, (left, right) in enumerate(zip(a, b)):
        for k, v in left.items():
            w = right[k]
            if k in INTS or k == "input" or (not i and k.startswith("initial.")):
                require(np.array_equal(v, w), "Fixture mismatch " + k)
                continue
            delta = np.abs(v.astype(np.float64) - w)
            mask = delta > ATOL + RTOL * np.abs(w.astype(np.float64))
            zeros = k.startswith("gradient.") and np.any(w) and not np.any(v)
            result[f"{i + 1}/{k}"] = dict(
                max_abs=float(delta.max()), mismatches=int(mask.sum()), lost_gradient=bool(zeros)
            )
    return result


def read(root, spec, backend):
    run = json.loads((root / "run.json").read_bytes())
    require(
        run["contract"] == spec
        and run["backend"] == backend
        and run["driver_fallback"] in ([0] if backend == "jittor" else [None]),
        "Driver identity or fallback",
    )
    require(run["recovery"] == "weights_restored", "Incomplete restoration")
    require(run["core_commit"] == (lock()["core_commit"] if backend == "jittor" else None), "Core")
    require(set(run["ranks"]) == {str(i) for i in range(spec["workers"])}, "Wrong worker set")
    case = spec["case"]
    data, seen = {}, set()
    for key, info in run["ranks"].items():
        require(info["rank"] == int(key) and info["world"] == spec["workers"], "Wrong rank")
        for name in ("python", "backend", "torch_version", "torch_file"):
            require(info[name] == run[name], "Wrong worker " + name)
        require(
            info["fallback_delta"] == run["driver_fallback"]
            and info["hardware"]
            and info["node"]
            and info["device"] == spec["device"],
            "Worker placement",
        )
        if spec["device"] == "cuda":
            gpu = (info["node"], info["gpu"])
            require(info["gpu"] and gpu[1] in info["visible"].split(",") and gpu not in seen, "GPU mapping")
            seen.add(gpu)
            expected = "cuda:" + str(info["visible"].split(",").index(gpu[1]))
        else:
            require(not info["gpu"] and not info["visible"], "CPU exposed GPU")
            expected = "cpu"
        require(info["placement"] == {k: expected for k in layout(case)}, "Tensor placement")
        path = root / f"rank-{key}.npz"
        require(sha(path) == info["sha256"], "Artifact digest mismatch")
        with np.load(path, allow_pickle=False) as arrays:
            require(
                set(arrays.files) == {f"{i}/{k}" for i in range(3) for k in layout(case)}, "Missing steps"
            )
            data[key] = [{k: arrays[f"{i}/{k}"] for k in layout(case)} for i in range(3)]
        check(case, data[key])
    if spec["workers"] > 1:
        for u, v in zip(data["0"], data["1"]):
            for k in u:
                if k.startswith(("initial.", "gradient.", "updated.")):
                    require(np.array_equal(u[k], v[k]), "Rank mismatch " + k)
    return run, data


def compare(candidate, reference, repeat):
    cfg = json.loads((reference / "run.json").read_bytes())["contract"]
    spec = contract(cfg["case"], cfg["device"])
    a, aa = read(candidate, spec, "torch" if repeat else "jittor")
    b, bb = read(reference, spec, "torch")
    require(reference.resolve() != candidate.resolve(), "Identical runs")
    for k in ("python", "torch_file"):
        require((a[k] == b[k]) == repeat, "Runtime mismatch " + k)
    detail = {r: differences(spec["case"], aa[r], bb[r]) for r in aa}

    def passed(num_steps):
        return all(
            not (x["mismatches"] or x["lost_gradient"])
            for rank in detail.values()
            for key, x in rank.items()
            if int(key.split("/")[0]) <= num_steps and not (num_steps == 1 and key.startswith("1/updated."))
        )

    return dict(
        contract=spec,
        native_repeat=repeat,
        first_step=passed(1),
        trajectory=passed(3),
        recovery=[run["recovery"] for run in (a, b)],
        detail=detail,
        inputs=[sha(r / "run.json") for r in (candidate, reference)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repeat", action="store_true")
    p.add_argument("candidate", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    record = compare(args.candidate, args.reference, args.repeat)
    args.output.write_text(json.dumps(record, indent=2))
    print(record["first_step"], record["trajectory"], record["recovery"])
    raise SystemExit(int(not record["trajectory"] or "failed" in record["recovery"]))
