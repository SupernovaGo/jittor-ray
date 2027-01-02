"""Find a documented entry or check the environment without starting a cluster."""

import argparse
from importlib import metadata
import os
import shlex

from ._examples import EXAMPLES
from .versions import RAY_VERSION, verify_ray

DOCS = "https://github.com/JittorEcosystem/jittor-ray/blob/main/docs/"


def find(query, device, en):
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
                print(" ", cmd + f' --record "$STATE/{example}/{target}/jittor"')
            elif args is not None:
                print(f'  python tools/example_command.py --ray-root "$RAY_ROOT" --device {target} {shlex.quote(path)}')
                if args[1]:
                    print("  setup:", args[1])
            elif page == "workflows":
                print(f'  python {entry} --ray-root "$RAY_ROOT" --backend jittor --device {target}'
                      f' --output "$STATE/{entry.split()[-1]}-{target}"'
                      + (' --whisper-model "$WHISPER_MODEL"' if entry.endswith(" whisper") else ""))
            else:
                print(" ", target, "·", entry)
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
    check = subs.add_parser("doctor", help="Inspect installed distributions and environment")
    check.add_argument("--runtime", action="store_true", help="Import Ray and Torch to verify the active frontend")
    fashion = subs.add_parser("fashion", help="Run a Ray Train FashionMNIST example")
    fashion.add_argument("--example", choices=("quickstart", "classification"), default="quickstart")
    fashion.add_argument("--backend", choices=("jittor", "torch"), required=True)
    fashion.add_argument("--device", choices=("cpu", "cuda"), required=True)
    fashion.add_argument("--record", metavar="DIR", help="Record three fixed updates in a new directory")
    compare = subs.add_parser("compare-fashion", help="Verify two native recordings and one Jittor recording")
    for name in ("reference", "repeat", "candidate", "output"):
        compare.add_argument("--" + name, required=True)
    args = parser.parse_args()
    if args.command == "fashion":
        from .fashion import run
        run(args.backend, args.device, args.example, args.record)
        return 0
    if args.command == "compare-fashion":
        from .fashion_parity import compare
        return compare(args.reference, args.repeat, args.candidate, args.output)
    if args.command == "doctor":
        return doctor(args.runtime)
    if not args.query.strip() or not find(args.query, args.device, args.en):
        parser.error("No recorded entry for that query and device. See docs/support.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
