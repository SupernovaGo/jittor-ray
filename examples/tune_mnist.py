"""Offline MNIST Tune trial with synthetic images."""

import argparse
from contextlib import nullcontext
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys

from types import FunctionType, SimpleNamespace

MODULE = "ray.tune.examples.mnist_pytorch"
REL = "tune/examples/mnist_pytorch.py"


def verify(ray, commit, digest):
    source = Path(ray.__file__).parent / REL
    if ray.__commit__ != commit or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise RuntimeError("Wrong official Ray Tune example source")


def train(config, evidence):
    import numpy as np
    import ray
    from ray import tune
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    verify(ray, evidence["commit"], evidence["digest"])
    is_jittor = evidence["backend"] == "jittor"
    if sys.executable != evidence["python"] or (
        hasattr(torch, "_torch_compat_install_context") != is_jittor
    ):
        raise RuntimeError("Wrong Torch implementation in Tune trial")
    ids = ray.get_runtime_context().get_accelerator_ids().get("GPU", [])
    if len(ids) != int(GPU) or (GPU and os.environ.get("CUDA_VISIBLE_DEVICES") != str(ids[0])) or torch.cuda.is_available() != GPU or (GPU and torch.cuda.device_count() != 1):
        raise RuntimeError(f"Wrong Tune trial GPU assignment: {ids}")
    scope = nullcontext()
    if is_jittor:
        import jittor

        if not Path(jittor.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
            raise RuntimeError("Unexpected Jittor package")
        before = int(jittor.core.backend_fallback_count())
        scope = jittor.runtime.scope(use_cuda=int(GPU), backend_fallback="error")

    official = importlib.import_module(MODULE)

    def loaders():
        def make_dataset(count, offset):
            pixels = ((np.arange(count * 28 * 28, dtype=np.float32) + offset) % 256) / 255
            labels = (np.arange(count, dtype=np.int64) + offset) % 10
            return TensorDataset(
                torch.tensor(pixels.reshape(count, 1, 28, 28), device="cpu"),
                torch.tensor(labels, device="cpu"),
            )

        return (DataLoader(make_dataset(64, 0), batch_size=16, shuffle=True),
                DataLoader(make_dataset(32, 11), batch_size=16))

    def checked_train(model, optimizer, data, device):
        target = next(model.parameters()).device
        if target.type != DEVICE or torch.device(device).type != DEVICE:
            raise RuntimeError(f"Official model is on {target}, expected {DEVICE}")
        return official.train_func(model, optimizer, data, device)

    def report(metrics, **kwargs):
        fallback = int(jittor.core.backend_fallback_count()) - before if is_jittor else None
        if fallback not in (None, 0):
            raise RuntimeError(f"Tune worker used {fallback} backend fallbacks")
        tune.report(dict(metrics, worker_gpu=str(ids[0]) if GPU else "", worker_device="cuda:0" if GPU else "cpu", fallback_delta=fallback),
                    **kwargs)

    original = official.train_mnist
    loop = FunctionType(original.__code__,
                        dict(vars(official), get_data_loaders=loaders,
                             train_func=checked_train, tune=SimpleNamespace(report=report)),
                        original.__name__)
    with scope:
        torch.manual_seed(2026)
        loop(config)


def main():
    global DEVICE, GPU, COLLECTIVE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("jittor", "torch"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if not __debug__:
        parser.error("Validation requires assertions enabled")
    backend = options.backend
    DEVICE = options.device
    GPU = DEVICE == "cuda"
    COLLECTIVE = "nccl" if GPU else "gloo"
    project = Path(__file__).resolve().parents[1]
    root = options.output.resolve()
    if root.is_relative_to(project):
        parser.error("Use a new output directory outside the repository")
    root.mkdir(parents=True)
    sys.path.insert(0, str(project / "tools"))
    from runtime import verify_sources
    from run_ray_worker import worker_environment
    import numpy as np
    import ray
    from ray import tune
    from ray.tune.schedulers import AsyncHyperBandScheduler

    lock = verify_sources()
    digest = lock["runtime_payload_sha256"][REL]
    verify(ray, lock["commit"], digest)
    assert len(list(filter(None, os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")))) == int(GPU)
    np.random.seed(2026)
    config = {"backend": backend, "python": sys.executable, "commit": lock["commit"], "digest": digest}
    ray.init(address="local", num_cpus=2, num_gpus=int(GPU), include_dashboard=False,
             runtime_env={"env_vars": worker_environment(backend, DEVICE)})
    try:
        tuner = tune.Tuner(
            tune.with_resources(tune.with_parameters(train, evidence=config), {"cpu": 2, "gpu": int(GPU)}),
            tune_config=tune.TuneConfig(
                metric="mean_accuracy", mode="max", scheduler=AsyncHyperBandScheduler(), num_samples=1),
            run_config=tune.RunConfig(name=backend, storage_path=str(root / "ray"),
                                      stop={"mean_accuracy": 0.98, "training_iteration": 5}),
            param_space={"lr": tune.loguniform(1e-4, 1e-2), "momentum": tune.uniform(0.1, 0.9)},
        )
        grid = tuner.fit()
        if len(grid) != 1 or grid.errors:
            raise RuntimeError(f"Expected one successful Tune trial: {grid.errors}")
        result = grid.get_best_result()
        frame = result.metrics_dataframe
        acc = frame["mean_accuracy"].tolist()
        assert len(acc) == 5 and frame["training_iteration"].tolist() == list(range(1, 6))
        assert all(math.isfinite(value) and 0 <= value <= 1 for value in acc)
        assert set(frame["worker_device"]) == {"cuda:0" if GPU else "cpu"}
        if backend == "jittor":
            assert frame["fallback_delta"].tolist() == [0] * 5
        report = dict(backend=backend, ray_commit=lock["commit"], source_sha256=digest,
                      gpu_count=int(GPU), train_samples=64, test_samples=32,
                      batch_size=16, trial_count=1, mean_accuracy=acc, best_config=result.config,
                      worker_device="cuda:0" if GPU else "cpu", worker_gpu=str(frame["worker_gpu"].iloc[-1]) if GPU else None,
                      fallback_delta=0 if backend == "jittor" else None)
        with (root / f"{backend}.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
        print(f"RESULT {backend}: 1 trial, 5 reports, accuracies {acc}", flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
