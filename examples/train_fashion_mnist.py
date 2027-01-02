"""Source checkout entry for the wheel's FashionMNIST launcher."""

import argparse
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jittor_ray.fashion import example_path, run, select_vision


if __name__ == "__main__":
    from tools.runtime import verify_sources
    verify_sources()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("jittor", "torch"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--example", choices=("quickstart", "classification"), required=True)
    args = parser.parse_args()
    run(args.backend, args.device, args.example)
