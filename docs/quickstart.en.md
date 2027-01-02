# Install and run

[中文](quickstart.md)

[Ray Data image roundtrip and classification](ray-data-images.en.md)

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
python -m pip install --no-deps .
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
python -m pip install --no-deps .
python examples/offline_training.py --backend torch --output "$STATE/oracle.json"
python tools/compare.py --candidate "$STATE/candidate.json" --oracle "$STATE/oracle.json" --output "$STATE/comparison.json"
```

The included task uses CPU and fixed float32 weights/inputs. Raw observations, caches and reports live under `$STATE`; use a new output filename for each run. GPU tasks require their platform SDK and separate validation.

## Check installation and locate a task

Run the installation block from the repository root. It installs the pinned dependencies first and uses `--no-deps` for the integration package to keep that environment intact. In a fresh environment, `python -m pip install .` installs the pinned packages, but you still need the frontend deployment and activation steps above. Keep the native reference environment separate.

```bash
jittor-ray doctor
jittor-ray doctor --runtime
jittor-ray find action_masking_rl_module.py --en
jittor-ray find streaming_tutorial.py --device cuda --en
```

The metadata check does not compile Jittor. The runtime check imports Torch, verifies the Ray wheel and frontend, and checks the optional RLlib integration when enabled. It does not verify a device or a training run. Run it inside the target job. For a worker check, follow [testing](testing.en.md).

`find` searches task names and source paths. Follow the linked instructions to set up the environment, paths and working directory before using the printed command. The wheel includes the index, integration code and FashionMNIST launcher. Commands under `examples/` or `tools/` require the jittor-ray checkout. For [scripts with recorded arguments](upstream-guide.en.md#arguments), add `--ray-root "$RAY_ROOT"` to `find` to verify the Ray file and print its launch command without a jittor-ray checkout. From a checkout, `python -m jittor_ray.cli find` also works before installation.

<a id="fashion"></a>

## Run FashionMNIST from the installed package

Training needs one environment. For comparison, prepare both environments at the top of this page and install the same jittor-ray build in each. Reserve eight CPUs on one Linux node. Regular training can run outside the checkout.

| Example | Training | Three-step comparison |
|---|---|---|
| `quickstart` | CPU runs the original Ray script including single-process and four-worker training. CUDA calls the original distributed training function with two workers | 64 images per worker, four workers on CPU or two on CUDA |
| `classification` | The original training function trains and evaluates for one epoch with two workers, 64 images per worker and Dropout enabled | Two workers with 16 images each, Dropout disabled and SGD momentum retained |

The first run downloads the dataset. For offline runs, put the extracted train and test images and labels under `/tmp/data/FashionMNIST/raw/`. Regular classification training reads `~/data/FashionMNIST/raw/`. Both recording modes use fixed training samples under `/tmp/data`. Temporary storage may be cleared between jobs.

### Environment and training

In the Jittor environment above, configure the torchvision source directory. The launcher selects this source before workers import torchvision. Custom scripts can reuse the same function.

```bash
python -m pip install pillow tqdm filelock
export VISION_SOURCE="$STATE/vision"
if [ ! -d "$VISION_SOURCE" ]; then
    git clone --no-checkout https://github.com/pytorch/vision.git "$VISION_SOURCE"
    git -C "$VISION_SOURCE" checkout 4260301135e34180d865426765487113f84e7707
fi
test "$(git -C "$VISION_SOURCE" rev-parse HEAD)" = 4260301135e34180d865426765487113f84e7707 || exit 1
```

```python
import ray
from jittor_ray.fashion import select_vision

select_vision()
ray.init(runtime_env={"worker_process_setup_hook": select_vision})
```

The commands below use CPU. Set `EXAMPLE=classification` for image classification.

```bash
export EXAMPLE=quickstart DEVICE=cpu RAY_TRAIN_V2_ENABLED=0
jittor-ray find torch_quick_start.py --device "$DEVICE"
jittor-ray fashion --example "$EXAMPLE" --backend jittor --device "$DEVICE"
```

Use matching torchvision in the native environment. The following is for CPU. For CUDA 12.8 use the `cu128` index for both torch and torchvision.

```bash
python -m pip install pillow tqdm filelock
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
jittor-ray fashion --example "$EXAMPLE" --backend torch --device "$DEVICE"
```

For CUDA, start in a fresh shell with exactly two visible devices, keeping the scheduler allocation. Set `DEVICE=cuda` in both environments. In Jittor keep the source, shim and vision settings above. Replace the CPU settings with the following and use a separate cache. Install the CUDA Toolkit and NCCL development libraries. Set `JT_BUILD_NCCL_INCLUDE_PATH` and `JT_BUILD_NCCL_LIB_PATH` for nonstandard NCCL locations.

```bash
export DEVICE=cuda JT_BACKEND=cuda JT_USE_CUDA=1 use_cuda=1
export JITTOR_HOME="$STATE/cache/candidate-cuda"
export JT_BUILD_USE_NCCL=1 JITTOR_TORCH_DISTRIBUTED_AUTO_INIT=1
export JT_BUILD_NVCC_PATH="$(command -v nvcc)" nvcc_path="$(command -v nvcc)"
```

### Reproduce L2 and L3

Run the measurement tools from the root of the matching jittor-ray checkout on the same node and device configuration. Set the same `STATE`, `EXAMPLE`, `DEVICE` and `RAY_TRAIN_V2_ENABLED=0` in both shells. Use a fresh output directory each time. Keep the Jittor shim out of the native environment.

**Native PyTorch environment, two independent runs**

```bash
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
OUT="$STATE/$EXAMPLE/$DEVICE"
for role in torch torch-repeat; do
    python -m tools.fashion_record --example "$EXAMPLE" --backend torch --device "$DEVICE" --output "$OUT/$role"
done
```

**Jittor environment with `JITTOR_SOURCE_ROOT` set as above**

```bash
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
OUT="$STATE/$EXAMPLE/$DEVICE"
python -m tools.fashion_record --example "$EXAMPLE" --backend jittor --device "$DEVICE" --output "$OUT/jittor"
python -m tools.fashion_parity --reference "$OUT/torch" --repeat "$OUT/torch-repeat" \
    --candidate "$OUT/jittor" --output "$OUT/comparison.json"
```

Recording calls the Ray training function with fixed initial weights and inputs, seed 2026 and one batch per worker per epoch for three updates. L2 compares first-step predictions, loss, input gradients and parameter gradients. L3 also checks all three updates and continuity between steps. Native runs must match exactly. Jittor uses an elementwise error limit of `1e-6 + 1e-5 × |reference|`. Inspect `l2`, `l3` and `errors` in `comparison.json`. A failed check exits nonzero. These three steps do not establish convergence, performance or checkpoint recovery.

<a id="detection"></a>

## Offline Ray Data object detection

The [example](../examples/ray_data_detection.py) reads the preprocessing and inference cells of the pinned Ray notebook. It uses four synthetic images, random weights, a 64-pixel resize and batches of two. It checks image preservation, label counts and box shapes. Empty detections are valid. This exercise does not measure accuracy.

Activate the Jittor environment above, set `VISION_SOURCE` and keep `JITTOR_HOME` set. Each inference actor routes torchvision NMS, batched NMS and RoIAlign to Jittor for one batch and restores the bindings on exit. For a native reference use a separate environment with matching PyTorch and torchvision and pass `--backend torch`. For `--device cuda`, configure CUDA with a separate compilation cache and one visible GPU. Preprocessing always runs on CPU.

For your own Ray Data actor, select the source in the worker before importing torchvision. Enter the operator context only around inference in a single-threaded process. It temporarily changes module bindings shared by the process. Do not overlap calls from multiple threads or asynchronous tasks. The bindings are restored on exit, including when inference raises. Native PyTorch workers should use their installed torchvision directly.

```python
from jittor_ray.vision import detection_ops, select_vision

select_vision()


def predict(model, images):
    import torch

    with torch.no_grad(), detection_ops():
        return model(images)
```

```bash
python -m pip install 'ray[data]==2.48.0' pillow
mkdir -p "$STATE"
export VISION_SOURCE="$STATE/vision"
if [ ! -d "$VISION_SOURCE" ]; then
    git clone --no-checkout https://github.com/pytorch/vision.git "$VISION_SOURCE"
    git -C "$VISION_SOURCE" checkout 4260301135e34180d865426765487113f84e7707
fi
test "$(git -C "$VISION_SOURCE" rev-parse HEAD)" = 4260301135e34180d865426765487113f84e7707 || exit 1
curl -fL https://raw.githubusercontent.com/ray-project/ray/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/examples/batch_inference_object_detection.ipynb -o "$STATE/detection.ipynb"
python examples/ray_data_detection.py --backend jittor --device cpu --notebook "$STATE/detection.ipynb"
```

## Torch activation settings for RLlib

[RLlib example configurations](rllib-config.en.md)

Some Ray 2.48 models expect an activation layer that can be constructed without arguments. If `relu` resolves to a function requiring a tensor, specify the layer name before building the module. Run this from the repository root with RLlib installed.

```python
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from jittor_ray.rllib import torch_model_config

settings = DefaultModelConfig(fcnet_activation="relu")
spec = RLModuleSpec(model_config=torch_model_config(settings))
assert spec.model_config["fcnet_activation"] == "ReLU"
```

`torch_model_config` takes a mapping or a `DefaultModelConfig` instance and returns a shallow dictionary copy. It translates `relu`, `elu` and `silu` to `ReLU`, `ELU` and `SiLU` only for the top-level `fcnet_activation`, `conv_activation`, `head_fcnet_activation`, `hidden_layer_activation`, `feature_net_activation`, `inverse_net_activation` and `forward_net_activation` fields. Custom objects and the original settings are preserved. Record explicit and default configurations separately.

<a id="lightning"></a>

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
