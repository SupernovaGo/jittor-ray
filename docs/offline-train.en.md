# Offline training and tuning

[中文](offline-train.md) · [English](offline-train.en.md) · [Quickstart](quickstart.en.md)

These examples use training functions from the pinned Ray release with locally generated samples. Each runs in its own process and writes results to a new directory outside the repository. Setup needs network access to fetch dependencies and the source script. Training uses no downloaded datasets or pretrained weights.

| Entry point | Scope | Checks |
|---|---|---|
| [MNIST tuning](../examples/tune_mnist.py) | Synthetic grayscale images, 64 training and 32 test samples, one trial | Five metric reports and device placement |
| [Distributed regression](../examples/tune_regression.py) | Synthetic data in place of S3 input, two workers | Three epochs of losses and checkpoint reload |
| [Transformers training](../examples/train_transformers.py) | Imports and training function from the source script, a small randomly initialized BERT and local vocabulary | Two workers, three updates, evaluation metrics and checkpoint files |

Use the CPU environment from the quickstart. For a native reference run in a separate PyTorch environment with `--backend torch`. For `--device cuda`, configure CUDA and omit `ACCELERATE_USE_CPU=true`. Expose one GPU for MNIST and two GPUs on one node for regression and BERT. These reduced workloads only check execution.

The upstream MNIST module imports torchvision at startup. In the native environment install the torchvision build matching your PyTorch wheel. Run the CPU commands with GPU visibility disabled. For CUDA set `CUDA_VISIBLE_DEVICES` to the GPUs assigned to this process.

```bash
mkdir -p "$STATE"
python -m pip install 'ray[data,train,tune]==2.48.0' pillow
run="$(mktemp -d "$STATE/train.XXXXXX")"
python examples/tune_mnist.py --backend jittor --device cpu --output "$run/mnist"
python examples/tune_regression.py --backend jittor --device cpu --output "$run/regression"

python -m pip install transformers==4.46.3 datasets==3.1.0 accelerate==1.1.1 evaluate==0.4.3 safetensors==0.4.5 huggingface-hub==0.26.5 tokenizers==0.20.3
curl -fL https://raw.githubusercontent.com/ray-project/ray/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/transformers/transformers_torch_trainer_basic.py -o "$run/transformers_example.py"
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 ACCELERATE_USE_CPU=true TOKENIZERS_PARALLELISM=false \
python examples/train_transformers.py --backend jittor --device cpu --source "$run/transformers_example.py" --output "$run/bert"
```
