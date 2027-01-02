"""One offline trial of Ray's Lightning tuning example in a fresh CPU process."""

import os
from pathlib import Path


def setup(candidate):
    import torch

    if hasattr(torch, "_torch_compat_install_context") != candidate:
        raise RuntimeError("Unexpected Torch runtime")
    if torch.cuda.is_available():
        raise RuntimeError("Expected CPU")
    if candidate:
        torch.compat_report_torch_api_version(True)
        from jittor_ray.vision import select_vision
        select_vision()
        from torchvision import transforms

        root = Path(os.environ["VISION_SOURCE"]).resolve()
        assert (
            Path(transforms.__file__).resolve()
            == root / "torchvision/transforms/__init__.py"
        )


def offline(name, **kwargs):
    import numpy as np
    from PIL import Image

    assert name == "ylecun/mnist"
    rng = np.random.default_rng(41)

    def split(n):
        return [
            {
                "image": Image.fromarray(
                    rng.integers(0, 256, (28, 28), dtype=np.uint8)
                ),
                "label": i % 10,
            }
            for i in range(n)
        ]

    return {"train": split(128), "test": split(64)}


def run(source, backend):
    import ray

    candidate = backend == "jittor"

    def prepare():
        setup(candidate)

    prepare()
    import pytorch_lightning as pl

    assert pl.__version__ == "1.9.5"
    scope = {"__name__": "offline_lightning", "__file__": str(source)}
    ray.init(
        address="local",
        num_cpus=6,
        num_gpus=0,
        include_dashboard=False,
        runtime_env={"worker_process_setup_hook": prepare},
    )
    code = source.read_text()
    # Expose the ResultGrid to the caller so that failed trials cannot count.
    assert code.count("results = tuner.fit()") == 1
    exec(
        compile(
            code.replace("results = tuner.fit()", "return tuner.fit()"),
            str(source),
            "exec",
        ),
        scope,
    )
    # Fix one representative point from the upstream search space on both backends.
    trial_config = dict(layer_1=32, layer_2=64, lr=0.001, batch_size=32)
    scope["load_dataset"] = offline
    from ray import tune
    from types import SimpleNamespace

    def fixed_trial(*args, **kwargs):
        assert set(kwargs["param_space"]) == set(trial_config)
        return tune.Tuner(*args, **dict(kwargs, param_space=trial_config))

    scope["tune"] = SimpleNamespace(**dict(vars(tune), Tuner=fixed_trial))
    grid = scope["tune_mnist"](num_samples=1, num_epochs=1, gpus_per_trial=0)
    assert len(grid) == 1 and not grid.errors
    assert grid[0].config == trial_config
    metrics = grid[0].metrics
    assert metrics["training_iteration"] == 1 and 0 <= metrics["acc"] <= 1
    return {"config": trial_config, "loss": float(metrics["loss"]), "accuracy": float(metrics["acc"])}
