"""Observers for the pinned training functions. Imported independently on each Ray worker."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools.fashion_parity import require, sha

from .loops import Observation
from .train_compare import HELPER, check, params


class Trace(Observation):
    def __init__(self, run, rank, world):
        super().__init__(run, rank, world)
        self.info["placement"] = {}
        self.root = Path(run["root"])
        self.active = None

    def initialize(self, model):
        import torch

        self.model = model
        layout = params(self.case)
        require(set(model.state_dict()) == set(layout) == set(dict(model.named_parameters())), "Parameters")
        rng = np.random.default_rng(2026)
        state = {}
        for k, shape in layout.items():
            value = rng.uniform(-0.05, 0.05, size=shape).astype(np.float32)
            if k.endswith("LayerNorm.weight"):
                value += 1
            if k.endswith("word_embeddings.weight"):
                value[0] = 0
            state[k] = torch.tensor(value, dtype=torch.float32, device=model.state_dict()[k].device)
        model.load_state_dict(state, strict=True)
        return model

    def save(self, name, tensor):
        require(tensor is not None and tensor.device.type == self.device, "Missing/misplaced " + name)
        if self.device == "cuda":
            require(
                tensor.device.index is not None
                and self.info["visible"].split(",")[tensor.device.index] == self.info["gpu"],
                "Wrong GPU",
            )
        self.info["placement"][name] = str(tensor.device)
        self.active[name] = tensor.detach().cpu().numpy().copy()

    def begin(self, batch):
        require(self.active is None, "Overlapping steps")
        self.active = {}
        self.batch = dict(batch)
        for k, v in batch.items():
            self.save(k, v)
        for k, v in self.model.named_parameters():
            self.save("initial." + k, v)

    def backward(self, output, loss):
        self.save("output", output)
        self.save("loss", loss)
        for name, param in self.model.named_parameters():
            self.save("gradient." + name, param.grad)
        for k, v in self.batch.items():
            require(np.array_equal(self.active[k], v.detach().cpu().numpy()), "Mutated input " + k)
        if "input" in self.batch:
            self.save("input_grad", self.batch["input"].grad)

    def end(self):
        for name, param in self.model.named_parameters():
            self.save("updated." + name, param)
        self.trace.append(self.active)
        self.active = None

    def finish(self):
        check(self.case, self.trace)
        self.arrays = self.trace[-1]
        super().finish()


def program(path, digest):
    require(sha(path) == digest, "Changed official example")
    tree = ast.parse(path.read_bytes(), filename=str(path))
    # The examples launch full trainers at module scope. Select only their train_func and imports.
    nodes = [
        x
        for x in tree.body
        if isinstance(x, (ast.Import, ast.ImportFrom))
        or isinstance(x, ast.FunctionDef)
        and x.name == "train_func"
    ]
    namespace = {"__name__": "pinned_training"}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def bert(obs, labels):
    from transformers import BertConfig, BertForSequenceClassification

    cfg = BertConfig(
        vocab_size=11 if labels == 5 else 9,
        num_labels=labels,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4 if labels == 5 else 2,
        intermediate_size=64,
        max_position_embeddings=32,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        classifier_dropout=0.0,
        attn_implementation="eager",
    )
    return obs.initialize(BertForSequenceClassification(cfg))


def transformers_example(ns, obs):
    from datasets import Dataset, DatasetDict
    from torch.utils.data import SequentialSampler
    from transformers import (
        BertTokenizerFast,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    def dataset(name):
        def split(offset):
            ids = [(i + offset) % 5 for i in range(1000)]
            return Dataset.from_dict({"text": [f"review word{i}" for i in ids], "label": ids})

        return DatasetDict(train=split(0), test=split(1))

    class Steps(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            obs.end()

    class MeasuredTrainer(Trainer):
        def _get_train_sampler(self, *args, **kwargs):
            return SequentialSampler(self.train_dataset)

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            if not model.training:
                return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            obs.begin(inputs)
            loss, outputs = super().compute_loss(model, inputs, return_outputs=True, **kwargs)
            self.prediction = outputs.logits
            self.train_value = loss
            return (loss, outputs) if return_outputs else loss

        def training_step(self, *args, **kwargs):
            result = super().training_step(*args, **kwargs)
            obs.backward(self.prediction, self.train_value)
            return result

    def arguments(**kw):
        kw.update(
            output_dir=str(obs.root / f"trainer-{obs.info['rank']}"),
            max_steps=3,
            per_device_train_batch_size=4,
            per_device_eval_batch_size=32,
            save_strategy="epoch",
            logging_steps=1,
            dataloader_pin_memory=False,
            disable_tqdm=True,
            seed=2026,
            use_cpu=obs.device == "cpu",
            optim="adamw_torch",
        )
        return TrainingArguments(**kw)

    def trainer(**kw):
        result = MeasuredTrainer(**kw)
        result.add_callback(Steps())
        return result

    def accuracy(predictions, references):
        return {"accuracy": float(np.mean(predictions == references))}

    ns.update(
        load_dataset=dataset,
        TrainingArguments=arguments,
        Trainer=trainer,
        AutoTokenizer=SimpleNamespace(
            from_pretrained=lambda name: BertTokenizerFast(
                vocab_file=str(obs.root / "vocab.txt"), model_max_length=16
            )
        ),
        AutoModelForSequenceClassification=SimpleNamespace(
            from_pretrained=lambda name, num_labels: bert(obs, num_labels)
        ),
        evaluate=SimpleNamespace(load=lambda *args: SimpleNamespace(compute=accuracy)),
    )
    ns["train_func"]({})


def lightning_example(ns, obs):
    import pytorch_lightning as pl
    import torch
    from pytorch_lightning.callbacks import ModelCheckpoint
    from torch.utils.data import DataLoader, TensorDataset

    original = ns["DummyModel"]

    class Measured(original):
        def forward(self, x):
            self.logits = super().forward(x)
            return self.logits

        def training_step(self, batch, batch_idx):
            x, y = batch
            x = x.detach().requires_grad_(True)
            obs.begin({"input": x, "labels": y})
            self.value = super().training_step((x, y), batch_idx)
            return self.value

        def on_after_backward(self):
            obs.backward(self.logits, self.value)

        def on_train_batch_end(self, outputs, batch, batch_idx):
            obs.end()

    path = obs.root / f"lightning-{obs.info['rank']}"

    def trainer(**kw):
        kw.update(
            max_steps=3,
            enable_progress_bar=False,
            default_root_dir=str(path),
            callbacks=[ModelCheckpoint(dirpath=str(path), save_last=True, save_top_k=0)],
        )
        return pl.Trainer(**kw)

    rng = np.random.default_rng(2026)
    x = torch.tensor(rng.standard_normal((128, 3)).astype("float32"))
    y = torch.tensor(rng.integers(0, 2, (128,), dtype="int64"))
    logger = ns["TensorBoardLogger"]

    def local_logger(name, save_dir):
        return logger(name=name, save_dir=save_dir.removeprefix("file:"))

    ns.update(
        TensorBoardLogger=local_logger,
        DummyModel=lambda: obs.initialize(Measured()),
        pl=SimpleNamespace(Trainer=trainer),
        dataloader=DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False),
    )
    ns["train_func"]({"save_dir": str(obs.root / "tensorboard")})


def worker(run):
    import ray.train.examples
    from ray import train

    spec = run["contract"]
    ctx = train.get_context()
    obs = Trace(run, ctx.get_world_rank(), ctx.get_world_size())
    path = Path(run["ray_source"]) / spec["official"]
    with obs.context:
        if obs.case == "lightning_exp_tracking_tensorboard":
            helper = path.with_name("lightning_exp_tracking_model_dl.py")
            require(sha(helper) == HELPER, "Changed helper")
            ray.train.examples.__path__.append(str(path.parents[1]))
        ns = program(path, spec["sha256"])
        if obs.case == "lightning_exp_tracking_tensorboard":
            import inspect

            require(Path(inspect.getfile(ns["DummyModel"])).resolve() == helper.resolve(), "Wrong helper")
        {
            "transformers_torch_trainer_basic": transformers_example,
            "lightning_exp_tracking_tensorboard": lightning_example,
        }[obs.case](ns, obs)
        obs.finish()
