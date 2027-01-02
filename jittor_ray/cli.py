"""Find a documented entry or check the environment without starting a cluster."""

import argparse
from importlib import metadata
import os
from pathlib import Path
import shlex

from ._examples import EXAMPLES, SOURCE_SHA256
from .commands import command
from .versions import RAY_VERSION, verify_ray

DOCS = "https://github.com/JittorEcosystem/jittor-ray/blob/main/docs/"


def activation_command(path, target):
    """Use the configured copy or the unmodified tree with the opt-in resolver."""
    script = '"${EX:?Set EX to the RLlib examples directory}/' + path.removeprefix("rllib/examples/") + '"'
    if path.endswith("/offline_rl.py"):
        return f"python {script} --stop-iters=1"
    if path.endswith("/train_w_bc_finetune_w_ppo.py"):
        return (f"python {script} --num-cpus=8 --num-env-runners=0 --num-learners=0 "
                "--num-gpus-per-learner=0 --framework=torch")
    launcher = "python"
    if path.endswith("/frame_stacking.py"):
        setup = ('import ale_py, gymnasium, runpy, sys; gymnasium.register_envs(ale_py); '
                 'sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")')
        launcher += " -c " + shlex.quote(setup)
    return (f"{launcher} {script} --enable-new-api-stack --framework=torch --num-cpus=8 "
            "--stop-iters=1 --stop-timesteps=4000 --num-env-runners=0 --num-learners=0 "
            f"--num-gpus-per-learner={int(target == 'cuda')} --no-tune")


def example_command(entry, target):
    """Use the data and output directories prepared in the linked guide."""
    base = f"python {entry} --backend jittor"
    if entry == "examples/lightning_tensorboard.py":
        return base + ' --directory "${tracking:?Set tracking as in the guide}"'
    if entry.endswith(" roundtrip"):
        return base + ' --source "${images:?Set images as in the guide}/source.py"'
    base += f" --device {target}"
    if entry.endswith(" classify"):
        return "HF_HUB_OFFLINE=1 " + base + ' --source "${images:?Set images as in the guide}/vit.ipynb"'
    if entry == "examples/ray_data_detection.py":
        return base + ' --notebook "${STATE:?Set STATE}/detection.ipynb"'
    run = "${run:?Set run as in the guide}"
    if entry == "examples/train_transformers.py":
        env = "HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false "
        if target == "cpu":
            env += "ACCELERATE_USE_CPU=true "
        return env + base + f' --source "{run}/transformers_example.py" --output "{run}/bert"'
    output = {"examples/tune_mnist.py": "mnist", "examples/tune_regression.py": "regression"}[entry]
    return base + f' --output "{run}/{output}"'


def find(query, device, en, ray_root=None):
    query = query.casefold()
    found = 0
    for key, (zh, eng, path, guide, entry, options) in EXAMPLES.items():
        if device and device not in options:
            continue
        if query not in " ".join([key, zh, eng, path, entry]).casefold():
            continue
        found += 1
        page, sep, anchor = guide.partition("#")
        url = page + (".en" if en else "") + ".md" + sep + anchor
        print(eng if en else zh, "·", path)
        for target, args in options.items():
            if device and device != target:
                continue
            if guide == "quickstart#fashion":
                example = entry.split()[-1]
                cmd = f"jittor-ray fashion --example {example} --backend jittor --device {target}"
                print(" ", cmd)
            elif args is not None:
                if ray_root is None:
                    lang = " --en" if en else ""
                    print(f'  jittor-ray find {shlex.quote(path)} --device {target} --ray-root "$RAY_ROOT"{lang}')
                    print(f'  # python tools/example_command.py --ray-root "$RAY_ROOT" --device {target} {shlex.quote(path)}')
                else:
                    record = SOURCE_SHA256[path], shlex.split(args[0]), args[1]
                    print(" ", command(ray_root, path, record))
                if args[1]:
                    print("  setup:", args[1])
            elif page == "workflows":
                print(f'  python {entry} --ray-root "$RAY_ROOT" --backend jittor --device {target}'
                      f' --output "$STATE/{entry.split()[-1]}-{target}"'
                      + (' --whisper-model "$WHISPER_MODEL"' if entry.endswith(" whisper") else ""))
            elif guide == "rllib-config#activations":
                print(" ", activation_command(path, target))
                print("  setup:", "Set JITTOR_RAY_RLLIB_ACTIVATIONS=1 or configure ReLU explicitly"
                      if en else "启用 JITTOR_RAY_RLLIB_ACTIVATIONS=1 或显式配置 ReLU")
            elif guide == "rllib-config#legacy":
                launch = ('from pathlib import Path; import runpy; '
                          'import ray.rllib.examples._old_api_stack as stack; '
                          'root = Path("examples/_old_api_stack").resolve(); '
                          'stack.__path__.append(str(root)); '
                          'runpy.run_path(str(root / "connectors/run_connector_policy.py"), run_name="__main__")')
                print("  python -c", shlex.quote(launch))
            else:
                print(" ", example_command(entry, target))
        print("  #", DOCS + ("validation.en.md#" if en else "validation.md#") + key)
        print(" ", DOCS + url)
    return found


def doctor(runtime):
    ok = True
    for name in ("ray", "jittor", "jittor-compat", "jittor-ray"):
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            version = "missing"
            ok = False
        print(name, version)
        if name == "ray" and version != RAY_VERSION:
            ok = False
    print("JITTOR_TORCH_SHIM", os.getenv("JITTOR_TORCH_SHIM", "unset"))
    print("JITTOR_RAY_RLLIB_ACTIVATIONS", os.getenv("JITTOR_RAY_RLLIB_ACTIVATIONS", "unset"))
    if runtime and ok:
        import ray
        import torch

        verify_ray(ray)
        ok = hasattr(torch, "_torch_compat_install_context")
        print("Torch frontend:", "Jittor" if ok else "not Jittor")
        if ok and os.getenv("JITTOR_RAY_RLLIB_ACTIVATIONS") == "1":
            from ray.rllib.models.utils import get_activation_fn

            ok = (hasattr(get_activation_fn, "_jittor_ray_original")
                  and get_activation_fn("relu", "torch") is torch.nn.ReLU)
            print("RLlib activation adapter:", "active" if ok else "inactive")
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    lookup = subs.add_parser("find", help="Print setup links and example entries without running them")
    lookup.add_argument("query", help="Task name, Ray source path or launcher")
    lookup.add_argument("--device", choices=["cpu", "cuda"])
    lookup.add_argument("--en", action="store_true")
    lookup.add_argument("--ray-root", type=Path,
                        help="Verify indexed Ray scripts and print their Python commands")
    check = subs.add_parser("doctor", help="Inspect installed distributions and environment")
    check.add_argument("--runtime", action="store_true", help="Import Ray and Torch to verify the active frontend")
    fashion = subs.add_parser("fashion", help="Run a Ray Train FashionMNIST example")
    fashion.add_argument("--example", choices=("quickstart", "classification"), default="quickstart")
    fashion.add_argument("--backend", choices=("jittor", "torch"), required=True)
    fashion.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    if args.command == "fashion":
        from .fashion import run
        run(args.backend, args.device, args.example)
        return 0
    if args.command == "doctor":
        return doctor(args.runtime)
    try:
        found = args.query.strip() and find(args.query, args.device, args.en, args.ray_root)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not found:
        parser.error("No recorded entry for that query and device. See docs/support.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
