"""Offline three-step Ray Train example with a small BERT model."""

import argparse
import ast
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from types import SimpleNamespace

EXAMPLE = "python/ray/train/examples/transformers/transformers_torch_trainer_basic.py"
WORKERS = 2
STEPS = 3


def load_train_function(source):
    parsed = ast.parse(source.read_bytes(), filename=str(source))
    # The script runs a four-worker trainer at module scope. Reuse its original
    # imports and function definition in the small offline configuration.
    entries = [node for node in parsed.body if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
    tree = ast.Module(body=entries, type_ignores=[])
    return compile(tree, str(source), "exec")


def train(config):
    from datasets import Dataset, DatasetDict
    import numpy as np
    import ray.train
    from ray.train.torch import get_device
    import torch
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast, Trainer, TrainingArguments

    source = Path(config["source"])
    assert ray.__commit__ == config["ray_commit"]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == config["source_sha256"]
    is_jittor = config["backend"] == "jittor"
    assert hasattr(torch, "_torch_compat_install_context") == is_jittor
    assert sys.executable == config["python"]
    rank = ray.train.get_context().get_world_rank()
    assert ray.train.get_context().get_world_size() == WORKERS
    assert torch.distributed.get_backend() == COLLECTIVE
    device = get_device()
    ids = ray.get_runtime_context().get_accelerator_ids().get("GPU", [])
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    assert device.type == DEVICE and len(ids) == int(GPU)
    if GPU:
        assert visible[device.index] == str(ids[0])
    else:
        assert not torch.cuda.is_available()
    root = Path(config["output"])

    def dataset(_name):
        def split(offset):
            return Dataset.from_dict(
                {"text": [f"review word{(index + offset) % 5}" for index in range(1000)],
                 "label": [(index + offset) % 5 for index in range(1000)]})
        return DatasetDict(train=split(0), test=split(1))

    def tokenizer(_name):
        return BertTokenizerFast(vocab_file=str(root / "vocab.txt"), model_max_length=16)

    def model(_name, num_labels):
        return BertForSequenceClassification(BertConfig(
            vocab_size=11, hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
            intermediate_size=64, max_position_embeddings=32, num_labels=num_labels))

    def accuracy(predictions, references):
        return {"accuracy": float(np.mean(np.asarray(predictions) == np.asarray(references)))}

    def args(**kwargs):
        kwargs.update(output_dir=str(root / f"{config['backend']}-worker-{rank}"),
                      max_steps=STEPS, per_device_train_batch_size=4, per_device_eval_batch_size=32,
                      save_strategy="epoch", logging_steps=1, dataloader_pin_memory=False,
                      disable_tqdm=True, seed=2026, use_cpu=not GPU)
        return TrainingArguments(**kwargs)

    trainer_box = []

    def observed_trainer(**kwargs):
        created = Trainer(**kwargs)
        assert created.args.device == device if GPU else created.args.device.type == "cpu"
        assert next(created.model.parameters()).device == device if GPU else next(created.model.parameters()).device.type == "cpu"
        trainer_box.append(created)
        return created

    scope = nullcontext()
    if is_jittor:
        import jittor
        assert Path(jittor.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
        before = int(jittor.core.backend_fallback_count())
        scope = jittor.runtime.scope(use_cuda=int(GPU), backend_fallback="error")
    with scope:
        namespace = {"__name__": "ray_official_transformers_example"}
        exec(load_train_function(source), namespace)
        namespace.update(load_dataset=dataset, AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer),
                         AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=model),
                         TrainingArguments=args, Trainer=observed_trainer,
                         evaluate=SimpleNamespace(load=lambda _name: SimpleNamespace(compute=accuracy)))
        torch.manual_seed(2026)
        namespace["train_func"](config)
        assert len(trainer_box) == 1 and trainer_box[0].state.global_step == STEPS
    fallback = int(jittor.core.backend_fallback_count()) - before if is_jittor else None
    assert fallback in (None, 0)
    with (root / f"{config['backend']}-rank-{rank}.json").open("x") as stream:
        json.dump(dict(rank=rank, device=str(device), gpu_id=str(ids[0]) if GPU else None, steps=STEPS,
                       fallback_delta=fallback, collective_backend=COLLECTIVE), stream)


def main():
    global DEVICE, GPU, COLLECTIVE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("jittor", "torch"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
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
    import ray
    from ray.train import RunConfig, ScalingConfig
    from ray.train.torch import TorchConfig, TorchTrainer

    lock = verify_sources()
    source = options.source.resolve()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "review"]
    vocab.extend(f"word{i}" for i in range(5))
    (root / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert ray.__commit__ == lock["commit"] and EXAMPLE in lock["examples"]
    assert digest == "f0635269bbb82900931931ad76d20cb0bde466215a85f6f23912042c19e60650"
    ray.init(address="local", num_cpus=6, num_gpus=2 * int(GPU), include_dashboard=False,
             runtime_env={"env_vars": worker_environment(backend, DEVICE)})
    try:
        result = TorchTrainer(
            train,
            train_loop_config=dict(backend=backend, source=str(source), source_sha256=digest,
                                   ray_commit=lock["commit"], python=sys.executable, output=str(root)),
            scaling_config=ScalingConfig(num_workers=WORKERS, use_gpu=GPU),
            torch_config=TorchConfig(backend=COLLECTIVE, timeout_s=150),
            run_config=RunConfig(storage_path=str(root / "ray"), name=backend),
        ).fit()
        workers = [json.loads((root / f"{backend}-rank-{rank}.json").read_text()) for rank in range(WORKERS)]
        assert len({worker["gpu_id"] for worker in workers}) == WORKERS if GPU else all(w["gpu_id"] is None for w in workers)
        assert math.isfinite(result.metrics["eval_loss"]) and 0 <= result.metrics["eval_accuracy"] <= 1
        assert result.checkpoint is not None
        with result.checkpoint.as_directory() as directory:
            path = Path(directory)
            assert list(path.rglob("config.json")) and list(path.rglob("model.safetensors"))
        report = dict(backend=backend, ray_commit=ray.__commit__, source_sha256=digest,
                      source_path=EXAMPLE, device=DEVICE, steps=STEPS, workers=workers,
                      eval_loss=result.metrics["eval_loss"], eval_accuracy=result.metrics["eval_accuracy"],
                      checkpoint_present=True)
        print(f"RESULT {backend}: steps={STEPS}, eval loss={report['eval_loss']}, checkpoint present")
        with (root / f"{backend}.json").open("x") as stream:
            json.dump(report, stream, indent=2)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
