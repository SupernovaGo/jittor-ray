"""Run one side of a pinned Ray training comparison on a local Ray cluster."""

import argparse
import json
import os
from pathlib import Path

from tools.runtime import external_output, verify_sources

from .common import check_install
from .loops import (
    bind,
    custom_trainer,
    identity,
    mnist_trial,
    regression,
    resume_worker,
)
from .tune_compare import ENTRIES, contract, require, sha, validate_run


def worker_environment(backend, device):
    env = {
        "JT_BACKEND": device,
        "JT_USE_CUDA": str(int(device == "cuda")),
        "use_cuda": str(int(device == "cuda")),
    }
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    if backend == "jittor":
        env["JITTOR_TORCH_SHIM"] = "1"
    return env


def tune_regression(run, gpu, storage):
    import numpy as np
    import ray
    from ray import tune
    from ray.train.examples.pytorch import tune_torch_regression_example as example

    def datasets():
        def dataset(offset):
            x = ((np.arange(800, dtype=np.float32).reshape(8, 100) + offset) % 32) / 32
            y = x[:, :3].sum(axis=1, keepdims=True)
            # Split evenly across ranks so each has nonzero input gradients at all three steps.
            order = [0, 2, 4, 6, 1, 3, 5, 7]
            items = [{"x": x[i], "y": y[i]} for i in order]
            return ray.data.from_items(items, override_num_blocks=2)

        return dataset(0), dataset(13)

    def tuner(trainer, param_space, tune_config):
        fixed = dict(epochs=3, lr=0.01, batch_size=4, hidden_size=1)
        return tune.Tuner(
            trainer,
            param_space={"train_loop_config": fixed},
            tune_config=tune_config,
            run_config=tune.RunConfig(storage_path=storage),
        )

    def worker(config):
        regression(config, run)

    selected = bind(example.tune_linear, get_datasets=datasets, Tuner=tuner, train_func=worker)
    return selected(num_workers=2, num_samples=1, use_gpu=gpu)


def execute(run):
    from ray import tune

    spec = run["contract"]
    case = spec["case"]
    gpu = spec["device"] == "cuda"
    storage = str(Path(run["root"]) / "ray")
    if case == "mnist_pytorch":
        worker = tune.with_parameters(mnist_trial, run=run)
        trial = tune.with_resources(worker, {"cpu": 2, "gpu": int(gpu)})
        return tune.Tuner(
            trial, param_space={"lr": 0.001, "momentum": 0.5}, run_config=tune.RunConfig(storage_path=storage)
        ).fit()[0]
    if case == "tune_torch_regression_example":
        return tune_regression(run, gpu, storage)
    return custom_trainer(run).fit()


def collect(run):
    root = Path(run["root"])
    result = execute(run) if "previous" not in run else resume(run)
    if result.error is not None:
        raise result.error
    run["ranks"] = {
        str(i): json.loads((root / f"rank-{i}.json").read_bytes()) for i in range(run["contract"]["workers"])
    }
    validate_run(run, run["contract"], run["backend"])
    (root / "run.json").write_text(json.dumps(run, indent=2) + "\n")


def resume(run):
    from ray import train
    from ray.train.torch import TorchTrainer

    prev = Path(run["previous"])
    (checkpoint,) = (prev / "ray").rglob("checkpoint_000001/model.pt")
    run["checkpoint_sha256"] = sha(checkpoint)
    return TorchTrainer(
        resume_worker,
        train_loop_config=run,
        scaling_config=train.ScalingConfig(num_workers=2, use_gpu=run["contract"]["device"] == "cuda"),
        resume_from_checkpoint=train.Checkpoint.from_directory(str(checkpoint.parent)),
        run_config=train.RunConfig(storage_path=str(Path(run["root"]) / "ray")),
    ).fit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=ENTRIES, required=True)
    parser.add_argument("--backend", choices=("torch", "jittor"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--data", type=Path, help="Directory with train image and label IDX gzip files")
    parser.add_argument("--output", type=external_output, required=True)
    args = parser.parse_args()
    cfg = verify_sources()
    spec = contract(args.case, args.device)
    env = worker_environment(args.backend, args.device)
    os.environ.update(env)
    if args.case == "mnist_pytorch" and not args.data:
        parser.error("Image tasks require --data")
    root = args.output
    root.mkdir()
    candidate = args.backend == "jittor"
    framework = check_install(cfg) if candidate else None

    import ray

    package = Path(ray.__file__).parent
    for name, digest in cfg["runtime_payload_sha256"].items():
        require(sha(package / name) == digest, "Installed Ray differs: " + name)
    run = dict(
        identity(args.backend, spec),
        root=str(root),
        contract=spec,
        data=str(args.data.resolve()) if args.data else None,
        framework=framework,
        core_commit=cfg["core_commit"] if candidate else None,
    )
    count = spec["workers"] if args.device == "cuda" else 0
    if count:
        import torch

        require(torch.cuda.device_count() == count, "Expose exactly the required GPU count")
    ray.init(
        address="local", num_cpus=8, num_gpus=count, include_dashboard=False, runtime_env={"env_vars": env}
    )
    try:
        collect(run)
        if args.case == "tune_torch_regression_example":
            (root / "resume").mkdir()
            collect(dict(run, root=str(root / "resume"), previous=str(root), contract=dict(spec, steps=1)))
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
