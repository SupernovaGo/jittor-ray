"""Launch the pinned Ray Train FashionMNIST examples on a single node."""

import hashlib
import os
from pathlib import Path
import runpy
import sys

from .versions import verify_ray

# Mirrored from upstream/lock.json for standalone wheel installations.
SOURCES = {
    "train/examples/pytorch/torch_quick_start.py":
        "bd0e44e523790f80654675547b66f6f0d598a8c1ef616155fdf89f83f7c2b5cd",
    "train/examples/pytorch/torch_fashion_mnist_example.py":
        "a2621bfde9a93e16c73f4ccec8ec97b7a462379d0e7258cc6fe47a040b0a6dbf",
}


def select_vision():
    import torch
    if not hasattr(torch, "_torch_compat_install_context"):
        raise RuntimeError("Expected the Jittor Torch shim")
    if not os.environ.get("VISION_SOURCE"):
        raise RuntimeError("Set VISION_SOURCE to the torchvision source directory (see jittor-ray find torch_quick_start.py)")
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


def run(backend, device, example, record=None):
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if backend == "jittor":
        os.environ.update(JT_BACKEND=device, JT_USE_CUDA=str(int(device == "cuda")),
                          use_cuda=str(int(device == "cuda")))
    import torch
    import ray

    verify_ray(ray)
    path = example_path(Path(ray.__file__).parent, {"runtime_payload_sha256": SOURCES}, example)
    if hasattr(torch, "_torch_compat_install_context") != (backend == "jittor"):
        raise RuntimeError("Unexpected Torch implementation")
    gpu = device == "cuda"
    if torch.cuda.is_available() != gpu:
        raise RuntimeError("Check device selection and CUDA_VISIBLE_DEVICES")
    if gpu and torch.cuda.device_count() != 2:
        raise RuntimeError("Expose exactly two GPUs for this example")
    env = {}
    if backend == "jittor":
        select_vision()
        env["worker_process_setup_hook"] = select_vision
    if example == "quickstart" or record is not None:
        # Populate the official cache once before any worker tries to download it.
        from ray.train.examples.pytorch.torch_quick_start import get_dataset
        get_dataset()
    ray.init(address="local", num_cpus=8, num_gpus=2 if gpu else 0,
             runtime_env=env, include_dashboard=False)
    try:
        if record is not None:
            from .fashion_record import record_run
            record_run(backend, device, example, Path(record).expanduser().resolve())
        elif example == "quickstart" and not gpu:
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
            result = trainer.fit()
            if result.error is not None:
                raise result.error
        print(f"Completed {example} with {backend} on {device}")
    finally:
        ray.shutdown()
