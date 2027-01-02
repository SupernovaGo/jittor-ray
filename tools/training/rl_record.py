"""Record a three-update learner trajectory in a fresh interpreter."""

import argparse
import contextlib
import json
import os
import socket
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools.fashion_parity import require, sha
from tools.fashion_record import cpu_model, identity
from tools.runtime import external_output, payload_digest, verify_sources

from .common import check_install, hashes, profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", help="Official source filename without .py")
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("role", choices=("torch", "torch-repeat", "jittor"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--ray-source", required=True, type=Path)
    parser.add_argument("--fp32-reference", type=Path)
    parser.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    args = parser.parse_args()
    if args.fp32_reference:
        if args.role != "torch" or args.dtype != "float64":
            parser.error("--fp32-reference is only used to initialize native FP64")
        args.fp32_reference = args.fp32_reference.resolve()
    args.ray_source = args.ray_source.resolve()
    args.output = args.output.resolve()
    if args.example == "fractional_gpus_per_learner":
        import ray

        ray.init(address="local", num_cpus=6, num_gpus=1, include_dashboard=False)
        try:
            ray.get(ray.remote(num_cpus=3, num_gpus=0.5, max_retries=0)(measure).remote(args))
        finally:
            ray.shutdown()
    else:
        measure(args)


def measure(args):
    case, device, role = args.example, args.device, args.role
    row = profile(case, device, args.dtype)
    cfg = verify_sources()
    source, digest = row["source"], row["source_sha256"]
    script = (args.ray_source / source).resolve()
    require(
        source.startswith("rllib/") and source in cfg["examples"] and sha(script) == digest,
        "Official example identity",
    )
    result = args.output.resolve() / role
    external_output(result)
    result.mkdir(parents=True, exist_ok=False)
    os.chdir(result)
    fixture = result.parent / "torch"
    backend = role.split("-")[0]
    gpu = int(device == "cuda")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    require(bool(visible) == bool(gpu) and "," not in visible, "Unexpected visible devices")
    cfg["core_commit"] = row.get("core_commit", cfg["core_commit"])
    if backend == "jittor":
        import jittor as jt

        install = check_install(cfg)
        initial = int(jt.core.backend_fallback_count())
    else:
        install = None
    import ray
    import torch

    if gpu and (row.get("tf32") is False or row["profile"] != "ppo"):
        require(os.environ.get("NVIDIA_TF32_OVERRIDE") == "0", "Disable TF32")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if backend == "torch" and row.get("reference_onednn") is False:
        torch.backends.mkldnn.enabled = False
    spec = dict(
        case=case,
        source=source,
        digest=digest,
        device=device,
        workers=1,
        steps=3,
        seed=2026,
        atol=1e-6,
        rtol=1e-5,
        dtype=args.dtype,
        algo=row["profile"],
        batch=row["batch"],
        reference_onednn=row.get("reference_onednn"),
        tf32=row.get("tf32"),
        version=cfg["version"],
        ray_commit=cfg["commit"],
        sources={},
        payload=payload_digest(cfg),
        tools=hashes(),
    )
    if args.fp32_reference:
        from .common import copy_fixture

        copy_fixture(args.fp32_reference, fixture, spec)
    run = identity(backend, spec)
    for name, expected in cfg["runtime_payload_sha256"].items():
        require(sha(Path(ray.__file__).parent / name) == expected, "Ray source: " + name)
    require(torch.cuda.is_available() == bool(gpu), "Wrong device mode")
    hardware = torch.cuda.get_device_name() if gpu else cpu_model()
    run.update(
        spec=spec,
        role=role,
        rank=0,
        pid=os.getpid(),
        hardware=hardware,
        node=socket.gethostname(),
        visible=visible,
        framework=install,
        core=cfg["core_commit"] if install else None,
        placement={},
    )
    arrays = {}
    source_arrays = {}
    input_vars = {}
    trace = []
    batch_file = fixture / "experience.json"
    tensor_file = fixture / "experience.npz"

    from .policies import TARGETS

    def cpu(v):
        return v.detach().cpu().numpy().copy()

    def encode(x):
        if isinstance(x, dict) or hasattr(x, "items"):
            items = {k: encode(v) for k, v in x.items()}
            return (
                ["pairs", list(items.items())]
                if case == "migrate_modelv2_to_new_api_stack_by_config"
                else ["dict", items]
            )
        if isinstance(x, (list, tuple)):
            return ["list" if isinstance(x, list) else "tuple", [encode(v) for v in x]]
        key = str(len(source_arrays))
        source_arrays[key] = cpu(x) if torch.is_tensor(x) else np.asarray(x)
        require(source_arrays[key].dtype.kind in "iufb", "Non-numeric input")
        return ["tensor", key]

    def capture(name, v):
        if isinstance(v, dict):
            for k, t in v.items():
                capture(name + "/" + str(k), t)
            return
        if isinstance(v, (list, tuple)):
            for i, t in enumerate(v):
                capture(name + "/" + str(i), t)
            return
        require(torch.is_tensor(v), "Non-tensor " + name)
        require(
            v.device.type == device and (not gpu or v.device.index == 0),
            "Misplaced " + name + " " + str(v.device),
        )
        require(name not in arrays, "Duplicate " + name)
        arrays[name] = cpu(v)
        run["placement"][name] = str(v.device)

    def decode(tree, key, dev):
        tag, x = tree
        if tag == "pairs":
            return {k: decode(v, key + "/" + str(k), dev) for k, v in x}
        if tag == "dict":
            return {k: decode(v, key + "/" + k, dev) for k, v in x.items()}
        if tag in ("list", "tuple"):
            items = [decode(v, key + "/" + str(i), dev) for i, v in enumerate(x)]
            return tuple(items) if tag == "tuple" else items
        v = torch.tensor(source_arrays[x], device=dev)
        if (
            (
                key.split("/")[2 if case in TARGETS else 1] in ("obs", "state_in")
                or key == "/_intrinsic_curiosity_model/new_obs"
            )
            and source_arrays[x].dtype.kind == "f"
            and "action_mask" not in key
        ):
            v = v.detach().requires_grad_(True)
            input_vars[key] = v
        capture("batch" + key, v)
        require(np.array_equal(arrays["batch" + key], source_arrays[x]), "Input changed " + key)
        return v

    state = SimpleNamespace(
        case=case,
        device=device,
        role=role,
        backend=backend,
        gpu=gpu,
        script=script,
        result=result,
        fixture=fixture,
        spec=spec,
        run=run,
        trace=trace,
        arrays=arrays,
        source_arrays=source_arrays,
        input_vars=input_vars,
        batch_file=batch_file,
        tensor_file=tensor_file,
        cpu=cpu,
        capture=capture,
        encode=encode,
        decode=decode,
        size=row.get("batch", 64),
        double=args.dtype == "float64",
        generate=role == "torch" and not args.fp32_reference,
    )
    if row["profile"] == "ccppo":
        from .ccppo import record
    elif row["profile"] == "cql":
        from .cql import record
    elif row["profile"] == "bc_ppo":
        from .bc_ppo import record
    elif row["profile"] == "appo":
        from .appo import record
    elif row["profile"] == "maml":
        from .maml import record
    elif case in TARGETS:
        from .multi import record
    else:
        from .ppo import record
    with jt.runtime.scope(use_cuda=gpu, backend_fallback="error") if install else contextlib.nullcontext():
        record(state)
    require(len(trace) == 3, "Missing updates")
    run["fallback"] = int(jt.core.backend_fallback_count()) - initial if install else None
    require(run["fallback"] in (None, 0), "Fallback detected")
    np.savez("trace.npz", **{f"{i}/{k}": v for i, row in enumerate(trace) for k, v in row.items()})
    run["trace"] = sha(result / "trace.npz")
    Path("run.json").write_text(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
