"""Run Ray 2.48's two-worker Lightning TensorBoard example on CPU."""

import argparse
import hashlib
from pathlib import Path
import runpy
import sys

SCRIPT = "lightning_exp_tracking_tensorboard.py"
HELPER = "lightning_exp_tracking_model_dl.py"
DIGESTS = {
    SCRIPT: "dc16f87c1c08209be691cd00fd885e53b9b83f740ad9229da1943e31bd33126d",
    HELPER: "39a852c5f5685f17c8d375c842aef911b9b7df8123a5b2b8c8fd2064b5457ca1",
}


def verify_example(directory):
    for name, digest in DIGESTS.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Expected the original Ray 2.48 file {name}")


def configure(backend):
    import torch

    if hasattr(torch, "_torch_compat_install_context") != (backend == "jittor"):
        raise RuntimeError("Unexpected Torch implementation")
    if backend == "jittor":
        torch.compat_report_torch_api_version(True)
    if torch.cuda.is_available():
        raise RuntimeError("This example requires a CPU-only process")


def run(backend, directory):
    from tools.runtime import verify_sources

    pin = verify_sources()
    verify_example(directory)
    configure(backend)
    import ray.cloudpickle
    import ray.train.examples

    if ray.__commit__ != pin["commit"] or ray.__version__ != pin["version"]:
        raise RuntimeError("Ray wheel does not match upstream/lock.json")

    def setup_worker():
        configure(backend)

    # Wheels may omit the example package. Send its definitions to workers.
    paths = ray.train.examples.__path__
    paths.append(str(directory.parent))
    try:
        from ray.train.examples.experiment_tracking import lightning_exp_tracking_model_dl as helper

        if Path(helper.__file__).resolve() != directory / HELPER:
            raise RuntimeError("A different Lightning example helper was imported")
        ray.cloudpickle.register_pickle_by_value(helper)
        try:
            ray.init(address="local", num_cpus=6, num_gpus=0, include_dashboard=False,
                     runtime_env={"worker_process_setup_hook": setup_worker})
            script = runpy.run_path(str(directory / SCRIPT), run_name="__main__")
            scaling = script["scaling_config"]
            if scaling.num_workers != 2 or scaling.use_gpu:
                raise RuntimeError("Expected two CPU workers")
            print(f"Completed Lightning TensorBoard with {backend} on two CPU workers")
        finally:
            ray.shutdown()
            ray.cloudpickle.unregister_pickle_by_value(helper)
    finally:
        paths.remove(str(directory.parent))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("torch", "jittor"), required=True)
    parser.add_argument("--directory", type=Path, required=True,
                        help="Ray source directory ending in examples/experiment_tracking")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    run(args.backend, args.directory.resolve())
