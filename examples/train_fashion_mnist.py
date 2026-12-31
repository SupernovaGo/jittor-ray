"""Launch the pinned Ray Train FashionMNIST examples on a single node."""

import argparse
import hashlib
import os
from pathlib import Path
import runpy
import sys


def select_vision():
    import torch
    if not hasattr(torch, "_torch_compat_install_context"):
        raise RuntimeError("Expected the Jittor Torch shim")
    source = Path(os.environ["VISION_SOURCE"]).resolve()
    sys.path.insert(0, str(source))
    try:
        import torchvision
        from torchvision.datasets import FashionMNIST
    finally:
        sys.path.pop(0)
    if (Path(torchvision.__file__).resolve() != source / "torchvision/__init__.py"
            or FashionMNIST.__module__ != "torchvision.datasets.mnist"):
        raise RuntimeError("Expected FashionMNIST from VISION_SOURCE")


def example_path(root, pin, example):
    name = "torch_quick_start" if example == "quickstart" else "torch_fashion_mnist_example"
    rel = f"train/examples/pytorch/{name}.py"
    path = root / rel
    if hashlib.sha256(path.read_bytes()).hexdigest() != pin["runtime_payload_sha256"][rel]:
        raise RuntimeError(f"Ray example differs from the pinned version: {rel}")
    return path


def run(backend, device, example):
    from tools.runtime import verify_sources
    import ray
    import torch

    pin = verify_sources()
    if (ray.__version__, ray.__commit__) != (pin["version"], pin["commit"]):
        raise RuntimeError("Unexpected Ray wheel")
    path = example_path(Path(ray.__file__).parent, pin, example)
    if hasattr(torch, "_torch_compat_install_context") != (backend == "jittor"):
        raise RuntimeError("Unexpected Torch implementation")
    gpu = device == "cuda"
    if torch.cuda.is_available() != gpu:
        raise RuntimeError("Check device selection and CUDA_VISIBLE_DEVICES")
    env = {}
    if backend == "jittor":
        select_vision()
        env["worker_process_setup_hook"] = select_vision
    ray.init(address="local", num_cpus=8, num_gpus=2 if gpu else 0,
             runtime_env=env, include_dashboard=False)
    try:
        if example == "quickstart" and not gpu:
            runpy.run_path(str(path), run_name="__main__")
        else:
            from ray.train import ScalingConfig
            from ray.train.torch import TorchTrainer

            def train(config):
                import torch
                from ray.train.torch import get_device
                if hasattr(torch, "_torch_compat_install_context") != (backend == "jittor"):
                    raise RuntimeError("Unexpected worker backend")
                if get_device().type != device:
                    raise RuntimeError("Unexpected worker device")
                if example == "quickstart":
                    from ray.train.examples.pytorch.torch_quick_start import train_func_distributed
                    train_func_distributed()
                else:
                    from ray.train.examples.pytorch.torch_fashion_mnist_example import train_func_per_worker
                    train_func_per_worker(config)

            trainer = TorchTrainer(
                train,
                scaling_config=ScalingConfig(num_workers=2, use_gpu=gpu),
                train_loop_config={"lr": 0.001, "epochs": 1, "batch_size_per_worker": 64},
            )
            trainer.fit()
        print(f"Completed {example} with {backend} on {device}")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("jittor", "torch"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--example", choices=("quickstart", "classification"), required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    run(args.backend, args.device, args.example)
