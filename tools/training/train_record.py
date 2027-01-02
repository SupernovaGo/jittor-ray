"""Run the selected Lightning or Transformers example and check its own checkpoint."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from tools.fashion_parity import require, sha
from tools.fashion_record import identity
from tools.runtime import external_output, verify_sources

from .common import check_install
from .train_compare import SOURCES, contract, params, read
from .train_workers import worker
from .tune_record import worker_environment


def execute(run):
    from ray import train
    from ray.train.torch import TorchTrainer

    spec = run["contract"]
    root = Path(run["ray_source"]) / spec["official"]
    require(sha(root) == spec["sha256"], "Unexpected source")
    case = spec["case"]
    output = run["root"]
    options = {}
    if case == "transformers_torch_trainer_basic":
        words = "review word0 word1 word2 word3 word4"
        (output / "vocab.txt").write_text(
            "\n".join(("[PAD] [UNK] [CLS] [SEP] [MASK] " + words).split()) + "\n"
        )
    s = train.ScalingConfig(num_workers=spec["workers"], use_gpu=spec["device"] == "cuda")
    r = train.RunConfig(storage_path=str(output / "ray"), name="trial")
    return TorchTrainer(worker, train_loop_config=run, scaling_config=s, run_config=r, **options).fit()


def restore(result, run):
    from pathlib import Path

    import torch

    spec = run["contract"]
    case = spec["case"]
    root = run["root"]
    device = spec["device"]
    if case == "lightning_exp_tracking_tensorboard":
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )

        events = list((root / "tensorboard").rglob("events.out.tfevents.*"))
        require(events, "No TensorBoard events")
        losses = []
        for path in events:
            reader = EventAccumulator(str(path)).Reload()
            if "train_loss" in reader.Tags()["scalars"]:
                losses.extend(reader.Scalars("train_loss"))
        losses.sort(key=lambda event: event.step)
        require([e.step for e in losses] == [0, 1, 2], "Missing reported losses")
        with np.load(root / "rank-0.npz", allow_pickle=False) as data:
            np.testing.assert_allclose(
                [e.value for e in losses],
                [data[f"{i}/loss"] for i in range(3)],
                rtol=spec["rtol"],
                atol=spec["atol"],
            )
        run["logged_loss"] = [e.value for e in losses]
        from torch import nn

        model = nn.Module()
        model.add_module("layer", nn.Linear(3, 1))
        ckpt = torch.load(root / "lightning-0/last.ckpt", map_location="cpu", weights_only=False)
        require(ckpt["global_step"] == 3, "Missing step")
        model.load_state_dict(ckpt["state_dict"], strict=True)
    else:
        from transformers import BertForSequenceClassification

        require(result.checkpoint is not None, "Missing Ray checkpoint")
        with result.checkpoint.as_directory() as directory:
            (weights,) = Path(directory).rglob("model.safetensors")
            model = BertForSequenceClassification.from_pretrained(weights.parent, local_files_only=True)
    model = model.to(device)
    require(set(model.state_dict()) == set(params(case)), "Wrong checkpoint keys")
    with np.load(root / "rank-0.npz", allow_pickle=False) as data:
        for k, tensor in model.state_dict().items():
            require(tensor.device.type == device, "Restoration device")
            require(
                np.array_equal(tensor.detach().cpu().numpy(), data["2/updated." + k]),
                "Restored mismatch " + k,
            )


def main():
    import ray
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=SOURCES, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--backend", choices=("torch", "jittor"), required=True)
    parser.add_argument("--output", type=external_output, required=True)
    parser.add_argument("--ray-source", required=True)
    args = parser.parse_args()
    cfg = verify_sources()
    spec = contract(args.case, args.device)
    env = worker_environment(args.backend, args.device)
    os.environ.update(env)
    out = args.output
    out.mkdir()
    candidate = args.backend == "jittor"
    framework = check_install(cfg) if candidate else None

    def configure():
        import torch

        if candidate:
            torch.compat_report_torch_api_version(True)
            require(torch.__version__ == torch.__torch_version__, "Lightning Torch API version")

    configure()
    if candidate:
        import jittor

        before = int(jittor.core.backend_fallback_count())
    from pathlib import Path

    for name, digest in cfg["runtime_payload_sha256"].items():
        require(sha(Path(ray.__file__).parent / name) == digest, "Ray runtime " + name)
    run = dict(
        identity(args.backend, spec),
        root=out,
        ray_source=str(Path(args.ray_source).resolve()),
        contract=spec,
        framework=framework,
        core_commit=cfg["core_commit"] if candidate else None,
    )
    count = spec["workers"] if args.device == "cuda" else 0
    if count:
        require(torch.cuda.device_count() == count, "GPU count")
    ray.init(
        address="local",
        num_cpus=8,
        num_gpus=count,
        include_dashboard=False,
        runtime_env={"env_vars": env, "worker_process_setup_hook": configure},
    )
    try:
        result = execute(run)
        if result.error:
            raise result.error
        run["ranks"] = {
            str(i): json.loads((out / f"rank-{i}.json").read_bytes()) for i in range(spec["workers"])
        }
        restore(result, run)
        run["recovery"] = "weights_restored"
        run["driver_fallback"] = int(jittor.core.backend_fallback_count()) - before if candidate else None
        run["root"] = str(out)
        (out / "run.json").write_text(json.dumps(run, indent=2))
        read(out, spec, args.backend)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
