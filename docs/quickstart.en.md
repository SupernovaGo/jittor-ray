# Install and run

[中文](quickstart.md)

Use separate Jittor and native PyTorch environments. Jittor needs a C++ compiler and complete Python development headers.

```bash
export STATE="${XDG_STATE_HOME:-$HOME/.local/state}/jittor-ray"
python3.11 -m venv "$STATE/candidate"
source "$STATE/candidate/bin/activate"
python -m pip install -r requirements.txt
export JITTOR_SOURCE_ROOT="$STATE/jittor-source"
git clone https://github.com/Jittor/jittor.git "$JITTOR_SOURCE_ROOT"
git -C "$JITTOR_SOURCE_ROOT" checkout 92efde5bfc62848c13f9512ad85567c223f8bb7d
python -m pip install "$JITTOR_SOURCE_ROOT" "$JITTOR_SOURCE_ROOT/compat"
export JITTOR_HOME="$STATE/cache/candidate"
export JT_BACKEND=cpu JT_USE_CUDA=0 use_cuda=0 CUDA_VISIBLE_DEVICES=""
export JT_BUILD_USE_MPI=0 JT_BUILD_USE_NCCL=0 JT_BUILD_USE_MKL=0 JT_BUILD_USE_CUTT=0
export JT_BUILD_NVCC_PATH="" nvcc_path="" DISABLE_MULTIPROCESSING=1 JT_USE_PARALLEL_OP_COMPILER=0
export JITTOR_TORCH_SHIM=1
python -m jittor.compat.shim.deploy --target "$STATE/shim"
python -m jittor.compat.shim.deploy --check --target "$STATE/shim"
export PYTHONPATH="$STATE/shim"
python examples/offline_training.py --backend jittor --output "$STATE/candidate.json"
```

The runner checks that the installed candidate comes from this clean source commit.

```bash
unset PYTHONPATH JITTOR_TORCH_SHIM JITTOR_SOURCE_ROOT
export JITTOR_HOME="$STATE/cache/oracle"
python3.11 -m venv "$STATE/oracle"
source "$STATE/oracle/bin/activate"
python -m pip install -r requirements.txt
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python examples/offline_training.py --backend torch --output "$STATE/oracle.json"
python tools/compare.py --candidate "$STATE/candidate.json" --oracle "$STATE/oracle.json" --output "$STATE/comparison.json"
```

The included task uses CPU and fixed float32 weights/inputs. Raw observations, caches and reports live under `$STATE`; use a new output filename for each run. GPU tasks require their platform SDK and separate validation.

## Use FashionMNIST in Ray training workers

The distributed training and image classification retests used Jittor `2f78cfaa`. Set `VISION_SOURCE` to the [torchvision source root](https://github.com/pytorch/vision/tree/4260301135e34180d865426765487113f84e7707) on storage accessible to each worker. It should contain the `torchvision/` directory. The retest used a Windows checkout with CRLF line endings.

In the Jittor environment, load the Torch compatibility layer before selecting the vision package. Run this code before the first torchvision import in each process that uses it.

```python
from pathlib import Path
import os
import sys


def select_vision():
    import torch

    root = Path(os.environ["VISION_SOURCE"]).resolve()
    sys.path.insert(0, str(root))
    try:
        import torchvision
        from torchvision.datasets import FashionMNIST
    finally:
        sys.path.remove(str(root))
    assert Path(torchvision.__file__).resolve() == root / "torchvision/__init__.py"
    assert FashionMNIST.__module__ == "torchvision.datasets.mnist"


select_vision()
```

For examples that create workers, register the setup function with `ray.init(runtime_env={"worker_process_setup_hook": select_vision})` before running the example. Retests used local FashionMNIST data with training shuffling enabled. This setup covers dataset imports only. Offline object detection also used explicit bindings for Jittor NMS, batched NMS and RoIAlign.

## Torch activation settings for RLlib

Some Ray 2.48 models expect an activation layer that can be constructed without arguments. If `relu` resolves to a function requiring a tensor, specify the layer name before building the module. Run this from the repository root with RLlib installed.

```python
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from tools.rllib_config import torch_model_config

settings = DefaultModelConfig(fcnet_activation="relu")
spec = RLModuleSpec(model_config=torch_model_config(settings))
assert spec.model_config["fcnet_activation"] == "ReLU"
```

`torch_model_config` takes a mapping or a `DefaultModelConfig` instance and returns a shallow dictionary copy. It translates `relu`, `elu` and `silu` to `ReLU`, `ELU` and `SiLU` only for the top-level `fcnet_activation`, `conv_activation`, `head_fcnet_activation`, `hidden_layer_activation`, `feature_net_activation`, `inverse_net_activation` and `forward_net_activation` fields. Custom objects and the original settings are preserved. Record explicit and default configurations separately.

## Lightning and TensorBoard

The [launcher](../examples/lightning_tensorboard.py) runs Ray's original script for five epochs on two CPU workers. The script cleans up its temporary logs when it finishes.

Run from the repository root in a dedicated CPU environment with Torch dependencies installed and the shim configured above. Before importing Lightning, the launcher calls `torch.compat_report_torch_api_version(True)` in the Jittor driver and workers so Lightning can select the appropriate Torch API. This setting is process-local. For a reference run, use a separate native environment and pass `--backend torch`. The native run skips the compatibility call.

```bash
python -m pip install pytorch-lightning==2.2.5 torchmetrics==0.11.4 tensorboard==2.19.0
export CUDA_VISIBLE_DEVICES="" RAY_TRAIN_V2_ENABLED=0
tracking="$STATE/ray-examples/experiment_tracking"
mkdir -p "$tracking"
for name in lightning_exp_tracking_tensorboard.py lightning_exp_tracking_model_dl.py; do
    curl -fL "https://raw.githubusercontent.com/ray-project/ray/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/$name" -o "$tracking/$name"
done
python examples/lightning_tensorboard.py --backend jittor --directory "$tracking"
```

[Official examples](upstream-guide.en.md) · [Testing](testing.en.md)
