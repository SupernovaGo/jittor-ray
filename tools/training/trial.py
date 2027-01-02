"""Record or compare an offline Lightning trial using the same data adapter as the user example."""

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from tools.fashion_parity import require, sha
from tools.runtime import ROOT, external_output, verify_sources

from .common import check_install, profile


def validate(data, dtype):
    params = {key.removeprefix("0/weight/") for key in data if key.startswith("0/weight/")}
    require(len(params) == 6, "Classifier parameter count")
    fields = {"input", "label", "output", "loss", "grad/input"} | {
        p + "/" + k for p in ("weight", "grad", "updated") for k in params
    }
    require(set(data) == {f"{i}/{k}" for i in range(3) for k in fields}, "Incomplete trial")
    for i in range(3):
        for key in fields:
            value = data[f"{i}/{key}"]
            require(value.size and np.isfinite(value).all(), "Invalid " + key)
            require(value.dtype == np.dtype("int64" if key == "label" else dtype), "Unexpected dtype " + key)
        require(np.any(data[f"{i}/grad/input"]), "Missing input gradient")
        require(any(np.any(data[f"{i}/grad/{k}"]) for k in params), "Missing model gradients")
        require(
            any(not np.array_equal(data[f"{i}/weight/{k}"], data[f"{i}/updated/{k}"]) for k in params),
            "No update",
        )
        if i:
            for k in params:
                require(
                    np.array_equal(data[f"{i}/weight/{k}"], data[f"{i - 1}/updated/{k}"]),
                    "Broken continuity " + k,
                )


def compare_runs(root):
    points = []
    ids = []
    hashes = {}
    for r in ("torch", "torch-repeat", "jittor"):
        folder = root / r
        f = folder / "run.json"
        hashes[r] = sha(f)
        record = json.loads(f.read_bytes())
        require(
            record["role"] == r and record["trace"] == sha(folder / "trace.npz"),
            "Unexpected role or changed trace",
        )
        require(
            record["fallback"] == (0 if r == "jittor" else None),
            "Unexpected backend fallback",
        )
        require(record["contract"]["helper"] == sha(ROOT / "examples/tune_lightning.py"), "Helper changed")
        require(record["contract"]["measurement"] == sha(Path(__file__)), "Measurement changed")
        spec = record["contract"]
        config = profile("mnist_ptl_mini", "cpu", spec["dtype"])
        require(
            spec["core"] == config["core_commit"]
            and spec["sha256"] == config["source_sha256"]
            and spec["ray_commit"] == verify_sources()["commit"],
            "Changed trial sources",
        )
        require(
            spec["steps"] == 3
            and spec["device"] == "cpu"
            and spec["seed"] == 2026
            and spec["atol"] == 1e-6
            and spec["rtol"] == 1e-5,
            "Unexpected trial configuration",
        )
        ids.append(record)
        with np.load(folder / "trace.npz", allow_pickle=False) as z:
            arrays = dict(z)
            validate(arrays, spec["dtype"])
            points.append(arrays)
    for k in ("torch_file", "python"):
        require(ids[0][k] == ids[1][k] != ids[2][k], "Interpreter isolation")
    require(
        ids[0]["contract"] == ids[1]["contract"] == ids[2]["contract"],
        "Different trial configurations",
    )

    def compare(actual, repeat):
        ref = points[0]
        require(actual.keys() == ref.keys(), "Different recorded fields")
        errors = []
        peaks = []
        for step in range(3):
            peak = 0.0
            for k, v in ref.items():
                if not k.startswith(str(step) + "/"):
                    continue
                x = actual[k]
                require(x.shape == v.shape and x.dtype == v.dtype, "Tensor shape or dtype changed")
                diff = float(np.max(np.abs(x.astype(float) - v)))
                peak = max(peak, diff)
                if repeat or k.split("/", 1)[1] in ("input", "label") or k.startswith("0/weight/"):
                    require(np.array_equal(x, v), k)
                if not np.allclose(x, v, rtol=1e-05, atol=1e-06) or (
                    "/grad/" in k and np.any(v) and (not np.any(x))
                ):
                    errors.append(dict(step=step + 1, field=k, max_abs=diff))
            peaks.append(peak)
        return dict(peak=peaks, errors=errors)

    report = dict(
        contract=ids[0]["contract"],
        inputs=hashes,
        repeat=compare(points[1], True),
        parity=compare(points[2], False),
    )
    errors = report["parity"]["errors"]
    report["first_step"] = not any(e["step"] == 1 and "/updated/" not in e["field"] for e in errors)
    report["trajectory"] = not errors
    (root / "comparison.json").write_text(json.dumps(report, indent=2))
    print(report["parity"]["peak"], report["parity"]["errors"][:2])
    sys.exit(int(bool(report["parity"]["errors"])))


def record(root, role, src, dtype):
    output = external_output(root / role)
    output.mkdir()
    os.chdir(output)
    row = profile("mnist_ptl_mini", "cpu", dtype)
    cfg = verify_sources()
    cfg["core_commit"] = row["core_commit"]
    require(
        sha(src) == row["source_sha256"] and row["source"] in cfg["examples"], "Official example identity"
    )
    import ray
    import torch

    from examples.tune_lightning import offline, setup

    candidate = role == "jittor"
    if candidate:
        import jittor as jt

        check_install(cfg)
        initial = jt.core.backend_fallback_count()
    else:
        require(
            torch.__version__ == "2.11.0+cu128" and str(torch._C.__file__).endswith(".so"),
            "Expected native PyTorch 2.11.0+cu128",
        )
    setup(candidate)
    require(ray.__commit__ == cfg["commit"], "Wrong Ray version")
    import pytorch_lightning as pl

    require(pl.__version__ == "1.9.5", "Expected Lightning 1.9.5")
    spec = dict(
        official="python/ray/tune/examples/mnist_ptl_mini.py",
        sha256=sha(src),
        device="cpu",
        seed=2026,
        ray_commit=ray.__commit__,
        core=cfg["core_commit"],
        dtype=dtype,
        steps=3,
        atol=1e-06,
        rtol=1e-05,
        measurement=sha(Path(__file__)),
        helper=sha(ROOT / "examples/tune_lightning.py"),
        config=dict(layer_1=32, layer_2=64, batch_size=32, lr=0.001),
    )
    data = {}

    def save(key, t):
        require(t.device.type == "cpu" and key not in data, "Unexpected placement or duplicate " + key)
        x = t.detach().cpu().numpy().copy()
        require(x.size and np.isfinite(x).all(), "Empty or non-finite trial tensor")
        if not key.endswith("/label"):
            require(x.dtype == np.dtype(dtype), (key, x.dtype))
        data[key] = x

    def measure():
        import random

        random.seed(2026)
        np.random.seed(2026)
        torch.manual_seed(2026)
        scope = dict(__name__="measured_trial", __file__=str(src))
        exec(compile(src.read_bytes(), str(src), "exec"), scope)
        scope["load_dataset"] = offline
        cfg = spec["config"]
        model = scope["LightningMNISTClassifier"](cfg)
        module = scope["MNISTDataModule"](batch_size=cfg["batch_size"])
        rng = np.random.default_rng(2026)
        params = dict(model.named_parameters())
        require(len(params) == 6, "Classifier parameter count")
        model.load_state_dict(
            {
                k: torch.tensor(rng.uniform(-0.05, 0.05, size=tuple(p.shape)).astype("float32"))
                for k, p in params.items()
            },
            strict=True,
        )
        if dtype == "float64":
            model.double()
        params = dict(model.named_parameters())
        original = module.setup

        def setup64(stage=None):
            original(stage)
            module.mnist_train = [(x.double(), y) for x, y in module.mnist_train]
            module.mnist_val = [(x.double(), y) for x, y in module.mnist_val]

        if dtype == "float64":
            module.setup = setup64

        class Observe(pl.Callback):
            def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
                self.key = str(batch_idx) + "/"
                self.x = batch[0].requires_grad_(True)
                save(self.key + "input", self.x)
                save(self.key + "label", batch[1])
                for k, p in params.items():
                    save(self.key + "weight/" + k, p)

            def on_before_backward(self, trainer, pl_module, loss):
                save(self.key + "loss", loss)

            def on_after_backward(self, trainer, pl_module):
                save(self.key + "grad/input", self.x.grad)
                for k, p in params.items():
                    save(self.key + "grad/" + k, p.grad)

            def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
                for k, p in params.items():
                    save(self.key + "updated/" + k, p)

        obs = Observe()
        forward = model.forward

        def observed(x):
            scores = forward(x)
            save(obs.key + "output", scores)
            return scores

        model.forward = observed
        trainer = pl.Trainer(
            max_steps=3,
            max_epochs=1,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            limit_val_batches=0,
            enable_progress_bar=False,
            callbacks=[obs],
        )
        trainer.fit(model, datamodule=module)
        require(trainer.global_step == 3, "Expected three updates")
        validate(data, dtype)

    with jt.runtime.scope(use_cuda=0, backend_fallback="error") if candidate else contextlib.nullcontext():
        measure()
    fallback = int(jt.core.backend_fallback_count() - initial) if candidate else None
    require(fallback in (0, None), "Unexpected backend fallback")
    np.savez("trace.npz", **data)
    Path("run.json").write_text(
        json.dumps(
            dict(
                contract=spec,
                role=role,
                python=sys.executable,
                torch_file=torch.__file__,
                torch_version=torch.__version__,
                fallback=fallback,
                trace=sha(Path("trace.npz")),
            ),
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("torch", "torch-repeat", "jittor", "compare"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--ray-source", type=Path)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    args = parser.parse_args()
    if args.role == "compare":
        compare_runs(args.output.resolve())
    else:
        if not args.ray_source:
            parser.error("--ray-source is required for recording")
        src = args.ray_source.resolve() / profile("mnist_ptl_mini", "cpu", args.dtype)["source"]
        record(args.output.resolve(), args.role, src, args.dtype)


if __name__ == "__main__":
    main()
