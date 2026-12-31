"""Offline Ray Train and Tune regression with synthetic inputs."""

import argparse
from contextlib import nullcontext
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys

from types import FunctionType

TUNE_REL = "train/examples/pytorch/tune_torch_regression_example.py"
TRAIN_REL = "train/examples/pytorch/torch_regression_example.py"


def verify(ray, evidence):
    if ray.__commit__ != evidence["commit"]:
        raise RuntimeError("Incorrect Ray revision")
    for relative, expected in evidence["sources"].items():
        if hashlib.sha256((Path(ray.__file__).parent / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Incorrect locked source: {relative}")


def train_worker(config, evidence):
    import ray
    import ray.train
    from ray.train.torch import get_device
    import torch

    verify(ray, evidence)
    backend = evidence["backend"]
    shim = backend == "jittor"
    assert sys.executable == evidence["python"] and hasattr(torch, "_torch_compat_install_context") == shim
    context = ray.train.get_context()
    rank = context.get_world_rank()
    assert context.get_world_size() == 2 and torch.distributed.get_backend() == COLLECTIVE
    ids = ray.get_runtime_context().get_accelerator_ids().get("GPU", [])
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    device = get_device()
    assert device.type == DEVICE and len(ids) == int(GPU)
    if GPU:
        assert visible[device.index] == str(ids[0])
    else:
        assert not torch.cuda.is_available()
    scope = nullcontext()
    if shim:
        import jittor
        assert Path(jittor.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
        before = int(jittor.core.backend_fallback_count())
        scope = jittor.runtime.scope(use_cuda=int(GPU), backend_fallback="error")
    from ray.train.examples.pytorch.torch_regression_example import train_func

    with scope:
        torch.manual_seed(2026)
        probe = torch.tensor([2.0, 3.0], device=device)
        assert probe.device == device and (probe * 2).sum().item() == 10
        history = train_func(config)
        assert len(history) == 3
    fallback = int(jittor.core.backend_fallback_count()) - before if shim else None
    assert fallback in (None, 0)
    with (Path(evidence["ranks"]) / f"rank-{rank}.json").open("x") as stream:
        json.dump(dict(rank=rank, worker_device=str(device), gpu_id=str(ids[0]) if GPU else None, fallback_delta=fallback,
                       collective_backend=COLLECTIVE, epochs=len(history)), stream)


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
    import torch

    lock = verify_sources()
    ranks = root / f"{backend}-ranks"
    ranks.mkdir()
    evidence = dict(backend=backend, python=sys.executable, commit=lock["commit"], ranks=str(ranks),
                    sources={key: lock["runtime_payload_sha256"][key] for key in (TUNE_REL, TRAIN_REL)})
    verify(ray, evidence)
    assert hasattr(torch, "_torch_compat_install_context") == (backend == "jittor")
    assert len(list(filter(None, os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")))) == 2 * int(GPU)
    np.random.seed(2026)
    ray.init(address="local", num_cpus=6, num_gpus=2 * int(GPU), include_dashboard=False,
             runtime_env={"env_vars": worker_environment(backend, DEVICE)})

    def get_datasets():
        def dataset(count, offset):
            data = ((np.arange(count * 100, dtype=np.float32).reshape(count, 100) + offset) % 32) / 32
            labels = data[:, :3].sum(axis=1, keepdims=True)
            rows = [{"x": features, "y": target} for features, target in zip(data, labels)]
            return ray.data.from_items(rows).repartition(4)

        return dataset(64, 0), dataset(32, 13)

    def worker(config):
        return train_worker(config, evidence)

    try:
        original = importlib.import_module(
            "ray.train.examples.pytorch.tune_torch_regression_example").tune_linear
        run = FunctionType(original.__code__, dict(vars(sys.modules[original.__module__]),
                           get_datasets=get_datasets, train_func=worker), original.__name__)
        result = run(num_workers=2, num_samples=1, use_gpu=GPU)
        if result.error is not None:
            raise RuntimeError("Tune trial failed") from result.error
        table = result.metrics_dataframe
        losses = table["loss"].tolist()
        assert table["training_iteration"].tolist() == [1, 2, 3] and all(map(math.isfinite, losses))
        workers = [json.loads((ranks / f"rank-{i}.json").read_text()) for i in range(2)]
        assert len({record["gpu_id"] for record in workers}) == 2 if GPU else all(r["gpu_id"] is None for r in workers)
        assert result.checkpoint is not None
        with result.checkpoint.as_directory() as directory:
            state = torch.load(Path(directory) / "model.pt", map_location="cpu")
        assert set(state) == {"0.weight", "0.bias", "2.weight", "2.bias"}
        assert all(value.device.type == "cpu" and torch.isfinite(value).all().item() for value in state.values())
        report = dict(backend=backend, ray_commit=lock["commit"], source_sha256=evidence["sources"],
                      gpu_count=2 * int(GPU), train_samples=64, test_samples=32,
                      trial_count=1, losses=losses, workers=workers, checkpoint_readable=True,
                      fallback_delta=0 if backend == "jittor" else None)
        with (root / f"{backend}.json").open("x") as stream:
            json.dump(report, stream, indent=2)
        print(f"RESULT {backend}: two workers, losses={losses}, checkpoint readable", flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
