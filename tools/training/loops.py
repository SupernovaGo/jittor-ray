"""Pinned one- or three-step measurements in pinned Ray example loops. No edits to installed modules."""

import gzip
import json
import os
import platform
import socket
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools.fashion_record import bind, identity

from .tune_compare import ENTRIES, parameters, require, sha, validate_tensors


def select_vision(backend):
    if backend == "jittor":
        from jittor_ray.vision import select_vision as activate

        activate()
    import torchvision

    require(
        torchvision.datasets.MNIST.__module__ == "torchvision.datasets.mnist", "Real MNIST dataset required"
    )
    source = Path(torchvision.__file__).parent / "datasets/mnist.py"
    return dict(
        path=torchvision.__file__, version=getattr(torchvision, "__version__", None), mnist_sha256=sha(source)
    )


def images(root, count, normalize):
    import torch

    checksums = {
        "images-idx3": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
        "labels-idx1": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    }

    def read(name, offset, length):
        require(sha(Path(root) / ("train-" + name + "-ubyte.gz")) == checksums[name], "Unexpected MNIST file")
        with gzip.open(Path(root) / ("train-" + name + "-ubyte.gz"), "rb") as f:
            f.read(offset)
            return np.frombuffer(f.read(length), dtype=np.uint8, count=length)

    pixels = read("images-idx3", 16, count * 784).reshape(count, 1, 28, 28)
    x = pixels.astype(np.float32) / 255
    if normalize:
        x = (x - 0.1307) / 0.3081
    y = read("labels-idx1", 8, count).astype(np.int64)
    return torch.tensor(x, device="cpu"), torch.tensor(y, device="cpu")


class Observation:
    """Collect a snapshot after backward and before the optimizer mutates parameters."""

    def __init__(self, run, rank, world):
        import ray
        import torch

        self.run = run
        spec = run["contract"]
        self.case, self.device = spec["case"], spec["device"]
        self.info = identity(run["backend"], spec)
        ids = ray.get_runtime_context().get_accelerator_ids().get("GPU", [])
        require(len(ids) == int(self.device == "cuda"), "Unexpected Ray GPU assignment")
        self.info.update(
            rank=rank,
            world=world,
            node=socket.gethostname(),
            gpu=str(ids[0]) if ids else "",
            visible=os.getenv("CUDA_VISIBLE_DEVICES", ""),
            device=self.device,
            hardware=torch.cuda.get_device_name() if ids else platform.machine(),
        )
        self.context = nullcontext()
        self.arrays = None
        self.trace = []
        if run["backend"] == "jittor":
            import jittor

            require(
                Path(jittor.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),
                "Jittor outside the selected environment",
            )
            self.info.update(jittor_file=jittor.__file__, jittor_version=jittor.__version__)
            self.before = int(jittor.core.backend_fallback_count())
            self.context = jittor.runtime.scope(use_cuda=int(bool(ids)), backend_fallback="error")
        if self.case == "mnist_pytorch":
            self.info["vision"] = select_vision(run["backend"])

    def initialize(self, model):
        import torch

        self.model = model
        weights = parameters(self.case)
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
            if len(self.trace) < self.run["contract"]["steps"]:
                tensors = dict(
                    input=self.x,
                    target=self.target,
                    output=self.output,
                    loss=self.value,
                    input_grad=self.x.grad,
                )
                for name, param in self.model.named_parameters():
                    tensors["parameter." + name] = param
                    tensors["gradient." + name] = param.grad
                self.arrays = {}
                self.info["placement"] = {}
                for name, tensor in tensors.items():
                    require(
                        tensor is not None and tensor.device.type == self.device,
                        "Missing or misplaced tensor: " + name,
                    )
                    self.info["placement"][name] = str(tensor.device)
                    if self.device == "cuda":
                        index = tensor.device.index
                        require(
                            index is not None and self.info["visible"].split(",")[index] == self.info["gpu"],
                            "Tensor outside the assigned device: " + name,
                        )
                    self.arrays[name] = tensor.detach().cpu().numpy().copy()
                require(np.array_equal(self.original, self.x.detach().cpu().numpy()), "Input mutated")
                result = optimizer.step()
                for name, param in self.model.named_parameters():
                    key = "updated." + name
                    self.info["placement"][key] = str(param.device)
                    self.arrays[key] = param.detach().cpu().numpy().copy()
                validate_tensors(self.case, self.arrays)
                self.trace.append(self.arrays)
                return result
            return optimizer.step()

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
            np.savez(f, **{f"{i}/{k}": v for i, row in enumerate(self.trace) for k, v in row.items()})
        self.info.update(fallback_delta=delta, sha256=sha(stem.with_suffix(".npz")))
        with stem.with_suffix(".json").open("x") as f:
            json.dump(self.info, f)


def mnist_trial(config, run):
    import torch
    from ray import tune

    obs = Observation(run, 0, 1)
    with obs.context:
        from ray.tune.examples import mnist_pytorch as example

        model = obs.initialize(example.ConvNet()).to(obs.device)
        opt = torch.optim.SGD(model.parameters(), **config)
        x, y = images(run["data"], 48, True)
        batch = (
            (obs.input(x[i : i + 16].to(obs.device)), y[i : i + 16].to(obs.device)) for i in range(0, 48, 16)
        )
        loop = bind(example.train_func, F=SimpleNamespace(nll_loss=obs.loss(example.F.nll_loss)))
        loop(model, obs.optimizer(opt), batch, torch.device(obs.device))
        obs.finish()
        tune.report({"loss": float(obs.arrays["loss"])})


def regression(config, run):
    from ray import train
    from ray.train.examples.pytorch import torch_regression_example as example

    ctx = train.get_context()
    obs = Observation(run, ctx.get_world_rank(), ctx.get_world_size())

    def epoch(data, model, loss_fn, optimizer, device):
        if not obs.trace:
            obs.initialize(model.module)
        batches = ((obs.input(x.to(device)), y.to(device)) for x, y in data)
        example.train_epoch(batches, model, obs.loss(loss_fn), obs.optimizer(optimizer), device)

    with obs.context:
        history = bind(example.train_func, train_epoch=epoch)(config)
        if ctx.get_world_rank() == 0:
            require(len(history) == 3 and np.isfinite(history[0]["loss"]), "Missing validation loss")
            obs.info["validation_loss"] = float(history[-1]["loss"])
        obs.finish()


def custom_trainer(run):
    """Load only the definition block, without running the module's top-level fit."""
    import ray
    import torch

    path = Path(ray.__file__).parent / ENTRIES["custom_trainer"]
    code = path.read_text().split("# __custom_trainer_end__")[0]
    namespace = {"__name__": "pinned_ray_custom_trainer"}
    exec(compile(code, str(path), "exec"), namespace)
    original = namespace["MyPytorchTrainer"]

    class MeasuredTrainer(original):
        def training_loop(self):
            obs = Observation(run, 0, 1)
            with obs.context:
                obs.initialize(self.model)
                self.optimizer = obs.optimizer(self.optimizer)
                api = SimpleNamespace(
                    float=torch.float,
                    unsqueeze=lambda x, dim: obs.input(torch.unsqueeze(x, dim)),
                    nn=SimpleNamespace(MSELoss=lambda: obs.loss(torch.nn.MSELoss())),
                )
                bind(original.training_loop, torch=api)(self)
                obs.finish()

    data = ray.data.from_items([{"x": i, "y": i} for i in range(3)], override_num_blocks=1)
    return MeasuredTrainer(datasets={"train": data})


def resume_worker(run):
    import torch
    from ray import train
    from ray.train.examples.pytorch import torch_regression_example as example

    from .tune_compare import compare_rank, load_rank

    ctx = train.get_context()
    rank = ctx.get_world_rank()
    obs = Observation(run, rank, ctx.get_world_size())
    with obs.context:
        device = train.torch.get_device()
        folder = Path(run["previous"])
        previous = json.loads((folder / "run.json").read_bytes())
        source = previous["ranks"][str(rank)]
        history = load_rank(folder, str(rank), source, 3)
        checkpoint = train.get_checkpoint()
        require(checkpoint is not None, "Resume checkpoint missing")
        with checkpoint.as_directory() as directory:
            file = Path(directory) / "model.pt"
            obs.info["checkpoint_sha256"] = sha(file)
            require(obs.info["checkpoint_sha256"] == run["checkpoint_sha256"], "Wrong checkpoint")
            state = torch.load(str(file), map_location="cpu")
        model = torch.nn.Sequential(torch.nn.Linear(100, 1), torch.nn.ReLU(), torch.nn.Linear(1, 1))
        model.load_state_dict(state, strict=True)
        for k, v in model.named_parameters():
            require(
                np.array_equal(v.detach().cpu().numpy(), history[1]["updated." + k]),
                "Checkpoint mismatch " + k,
            )
            require(
                np.array_equal(history[1]["updated." + k], history[2]["parameter." + k]), "Discontinuity " + k
            )
        model = train.torch.prepare_model(model)
        obs.model = model.module
        # Plain SGD has no momentum or other state to recover.
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        x = obs.input(torch.tensor(history[2]["input"], device=device))
        y = torch.tensor(history[2]["target"], device=device)
        example.train_epoch([(x, y)], model, obs.loss(torch.nn.L1Loss()), obs.optimizer(optimizer), device)
        same = compare_rank("tune_torch_regression_example", obs.trace[0], history[2], step=0)
        require(
            not any(v["mismatches"] for v in same.values()), "Restored step differs from uninterrupted step"
        )
        obs.info["resume"] = dict(source_run=sha(folder / "run.json"), step=3, comparisons=same)
        obs.finish()
