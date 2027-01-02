"""Run the Ray Train FashionMNIST training functions with deterministic fixture bindings."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
from types import FunctionType, SimpleNamespace
from uuid import uuid4

import numpy as np

from jittor_ray.fashion import session, select_vision
from .fashion_parity import RAW, contract, parameters, require, sha, validate_run, validate_step
from jittor_ray.versions import CORE_COMMIT


def bind(function, **overrides):
    """Supply deterministic data and observers only within this function."""
    return FunctionType(function.__code__, dict(function.__globals__, **overrides),
                        function.__name__, function.__defaults__, function.__closure__)


def cpu_model():
    path = Path("/proc/cpuinfo")
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def identity(backend, spec):
    import ray
    import torch

    require((ray.__version__, ray.__commit__) == (spec["version"], spec["ray_commit"]),
            "Ray version or commit mismatch")
    for name, digest in spec["sources"].items():
        require(sha(Path(ray.__file__).parent / name) == digest, "Source mismatch: " + name)
    require(hasattr(torch, "_torch_compat_install_context") == (backend == "jittor"),
            "Unexpected Torch implementation")
    if backend == "torch":
        require(torch._C.__file__.endswith((".so", ".pyd", ".dylib")), "Native Torch required")
    if backend == "jittor":
        require(os.environ["JT_BACKEND"] == spec["device"], "Wrong Jittor backend")
    return dict(python=sys.executable, torch_file=torch.__file__, torch_version=torch.__version__,
                backend=backend)


def images(count):
    import torch

    root = Path("/tmp/data/FashionMNIST/raw")
    for name, digest in RAW.items():
        require(sha(root / name) == digest, "Wrong FashionMNIST data: " + name)
    pixels = np.fromfile(root / "train-images-idx3-ubyte", dtype=np.uint8, offset=16, count=count * 784)
    labels = np.fromfile(root / "train-labels-idx1-ubyte", dtype=np.uint8, offset=8, count=count)
    x = pixels.reshape(count, 1, 28, 28).astype(np.float32) / 255
    return torch.tensor(x, device="cpu"), torch.tensor(labels.astype(np.int64), device="cpu")


class Observation:
    """Collect a snapshot after backward and before the optimizer mutates parameters."""

    def __init__(self, run, rank, world):
        import ray
        import torch

        self.run = run
        spec = run["contract"]
        self.device = spec["device"]
        self.info = identity(run["backend"], spec)
        ids = ray.get_runtime_context().get_accelerator_ids().get("GPU", [])
        require(len(ids) == int(self.device == "cuda"), "Unexpected Ray GPU assignment")
        self.info.update(rank=rank, world=world, node=socket.gethostname(),
                         gpu=str(ids[0]) if ids else "", visible=os.getenv("CUDA_VISIBLE_DEVICES", ""),
                         device=self.device, hardware=torch.cuda.get_device_name() if ids else cpu_model())
        self.context = nullcontext()
        self.arrays = None
        self.trace = []
        if run["backend"] == "jittor":
            import jittor
            self.info.update(jittor_file=jittor.__file__, jittor_version=jittor.__version__)
            self.before = int(jittor.core.backend_fallback_count())
            self.context = jittor.runtime.scope(use_cuda=int(bool(ids)), backend_fallback="error")
            select_vision()
        import torchvision
        require(torchvision.datasets.FashionMNIST.__module__ == "torchvision.datasets.mnist",
                "Expected torchvision FashionMNIST")
        self.info["vision"] = sha(Path(torchvision.__file__).parent / "datasets/mnist.py")

    def initialize(self, model):
        import torch

        self.model = model
        weights = parameters(self.run["contract"]["example"])
        initial = model.state_dict()
        require(set(initial) == set(weights), "Unexpected model state")
        rng = np.random.default_rng(self.run["contract"]["seed"])
        state = {}
        for key, shape in weights.items():
            scale = 1 / np.sqrt(np.prod(shape[1:])) if len(shape) > 1 else 0.05
            values = rng.uniform(-scale, scale, size=shape).astype(np.float32)
            state[key] = torch.tensor(values, device=initial[key].device)
        model.load_state_dict(state, strict=True)
        return model

    def input(self, x):
        self.x = x.detach().requires_grad_(True)
        self.original = self.x.detach().cpu().numpy().copy()
        return self.x

    def loss(self, function):
        def observe(output, target):
            self.output, self.target = output, target
            self.value = function(output, target)
            return self.value
        return observe

    def optimizer(self, optimizer):
        def step():
            require(len(self.trace) < self.run["contract"]["steps"], "Extra optimizer step")
            tensors = dict(input=self.x, target=self.target, output=self.output,
                           loss=self.value, input_grad=self.x.grad)
            for name, param in self.model.named_parameters():
                tensors["parameter." + name] = param
                tensors["gradient." + name] = param.grad
            self.arrays = {}
            self.info["placement"] = {}
            for name, tensor in tensors.items():
                require(tensor is not None and tensor.device.type == self.device,
                        "Missing or misplaced tensor: " + name)
                self.info["placement"][name] = str(tensor.device)
                if self.device == "cuda":
                    index = tensor.device.index
                    require(index is not None and
                            self.info["visible"].split(",")[index] == self.info["gpu"],
                            "Tensor outside the assigned device: " + name)
                self.arrays[name] = tensor.detach().cpu().numpy().copy()
            require(np.array_equal(self.original, self.x.detach().cpu().numpy()), "Input mutated")
            result = optimizer.step()
            for name, param in self.model.named_parameters():
                key = "updated." + name
                self.info["placement"][key] = str(param.device)
                self.arrays[key] = param.detach().cpu().numpy().copy()
            validate_step(self.run["contract"]["example"], self.arrays, self.trace[-1] if self.trace else None)
            self.trace.append(self.arrays)
            return result
        return SimpleNamespace(step=step, zero_grad=optimizer.zero_grad)

    def finish(self):
        require(self.arrays is not None, "Training did not reach optimizer.step")
        delta = None
        if self.run["backend"] == "jittor":
            import jittor
            delta = int(jittor.core.backend_fallback_count()) - self.before
            require(delta == 0, "Backend fallback")
        stem = Path(self.run["root"]) / f"rank-{self.info['rank']}"
        with stem.with_suffix(".npz").open("xb") as f:
            require(len(self.trace) == self.run["contract"]["steps"], "Incomplete training")
            np.savez(f, **{f"{i}/{k}": v for i, row in enumerate(self.trace) for k,v in row.items()})
        self.info.update(fallback_delta=delta, sha256=sha(stem.with_suffix(".npz")))
        with stem.with_suffix(".json").open("x") as f:
            json.dump(self.info, f)


def train_worker(config):
    import ray.train.torch as rt
    import torch
    from ray import train

    ctx = train.get_context()
    world = ctx.get_world_size()
    obs = Observation(config, ctx.get_world_rank(), world)

    class Batches:
        def __init__(self, loader):
            self.loader = rt.prepare_data_loader(loader)
            self.sampler = self.loader.sampler

        def __iter__(self):
            for x, y in self.loader:
                yield (obs.input(x) if torch.is_grad_enabled() else x), y

        def __len__(self):
            return len(self.loader)

    api = SimpleNamespace(prepare_data_loader=Batches, prepare_model=rt.prepare_model)
    local_ray = SimpleNamespace(train=SimpleNamespace(torch=api, get_context=train.get_context,
                                                      report=train.report))
    args = dict(ray=local_ray,
                nn=SimpleNamespace(CrossEntropyLoss=lambda: obs.loss(torch.nn.CrossEntropyLoss())),
                torch=SimpleNamespace(no_grad=torch.no_grad, optim=SimpleNamespace(
                    SGD=lambda *a, **kw: obs.optimizer(torch.optim.SGD(*a, **kw)))))
    with obs.context:
        if config["contract"]["example"] == "quickstart":
            from ray.train.examples.pytorch import torch_quick_start as example

            def dataset():
                return torch.utils.data.TensorDataset(*images(64 * world))

            bind(example.train_func_distributed, **args, get_dataset=dataset,
                 DataLoader=lambda ds, batch_size, shuffle: example.DataLoader(ds, batch_size=batch_size),
                 NeuralNetwork=lambda: obs.initialize(example.NeuralNetwork()))()
        else:
            from ray.train.examples.pytorch import torch_fashion_mnist_example as example

            def loaders(batch_size):
                size = batch_size * world
                x, y = images(2 * size)
                x = (x - 0.28604) / 0.32025
                return tuple(example.DataLoader(
                    torch.utils.data.TensorDataset(x[i:i + size], y[i:i + size]),
                    batch_size=batch_size, shuffle=False) for i in (0, size))

            def model():
                network = example.NeuralNetwork()
                for ix in (2, 5):
                    layer = network.linear_relu_stack[ix]
                    require(isinstance(layer, torch.nn.Dropout), "Unexpected Dropout position")
                    layer.p = config["contract"]["dropout"]
                return obs.initialize(network)

            train_fn = bind(example.train_func_per_worker, **args, NeuralNetwork=model,
                            get_dataloaders=loaders)
            train_fn(dict(epochs=3, lr=0.001, batch_size_per_worker=16))
        obs.finish()


def check_framework():
    """Check the installed Jittor Python sources against a clean pinned checkout."""
    import jittor

    if not os.getenv("JITTOR_SOURCE_ROOT"):
        raise ValueError("Recording requires JITTOR_SOURCE_ROOT pointing at the pinned Jittor checkout")
    root = Path(os.environ["JITTOR_SOURCE_ROOT"]).resolve()
    git = ["git", "-C", str(root)]
    require(subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() == CORE_COMMIT
            and not subprocess.check_output(git + ["status", "--porcelain", "--untracked-files=no"]),
            "Expected clean Jittor checkout at " + CORE_COMMIT)
    base = Path(jittor.__file__).resolve().parent
    for path in base.rglob("*.py"):
        rel = path.relative_to(base)
        source = root / "python/jittor" / rel
        if rel.as_posix() == "compat/shim/_entry/torch/__init__.py":
            source = root / "compat/shim/resources/torch/__init__.py"
        elif rel.parts[0] in ("compat", "src", "backends") and (root / rel).is_file():
            source = root / rel
        require(source.is_file() and sha(path) == sha(source), f"Installed Jittor differs: {rel}")
    return CORE_COMMIT


def record_run(backend, device, example, root):
    from ray import train
    from ray.train.torch import TorchTrainer

    spec = contract(device, example)
    core = check_framework() if backend == "jittor" else None
    root.mkdir(parents=True, exist_ok=False)
    run = dict(identity(backend, spec), root=str(root), contract=spec, core_commit=core, run_id=uuid4().hex)
    trainer = TorchTrainer(train_worker, train_loop_config=run,
                           scaling_config=train.ScalingConfig(num_workers=spec["workers"], use_gpu=device == "cuda"),
                           run_config=train.RunConfig(storage_path=str(root / "ray")))
    result = trainer.fit()
    if result.error is not None:
        raise result.error
    run["ranks"] = {str(i): json.loads((root / f"rank-{i}.json").read_bytes()) for i in range(spec["workers"])}
    validate_run(run, spec, backend)
    with (root / "run.json").open("x", encoding="utf8") as stream:
        json.dump(run, stream, indent=2)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("jittor", "torch"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--example", choices=("quickstart", "classification"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with session(args.backend, args.device, args.example):
        if args.example == "classification":
            from ray.train.examples.pytorch.torch_quick_start import get_dataset
            get_dataset()
        record_run(args.backend, args.device, args.example, args.output.expanduser().resolve())
