# Validation records

[中文](validation.md) · [English](validation.en.md)

[L1 example results](l1-baseline.en.md) · Cumulative totals include paired retests across revisions. The baseline is the original full run.

| Scope | Environment | CPU | CUDA | All selected devices |
|---|---|---:|---:|---:|
| Cumulative | Jittor | 109/129 | 54/63 | 115/142 |
| Cumulative | Native PyTorch | 113/129 | 57/63 | 120/142 |
| Baseline | Jittor | 93/129 | 42/63 | 97/142 |
| Baseline | Native PyTorch | 113/129 | 57/63 | 120/142 |

Excluding 11 external framework environment checks, cumulative passes are Jittor 104/131 · Native PyTorch 109/131.

The L1 baseline uses `e05f8d44`, whose source tree matches upstream [`307663f9`](https://github.com/Jittor/jittor/commit/307663f936ac0fbaad7082e2b486276901fd4a87). A baseline result alone does not verify the pinned build `92efde5b`. † External framework, environment check only.

Retest on `92efde5b` · 14/18 tasks passed with both backends using the same configuration on all selected devices. Includes explicit settings and offline inference. The historical L1 totals are unchanged.

Retest on `5683a577` · 1/5 tasks passed with both backends using the same configuration on all selected devices. The historical L1 totals are unchanged.

Retest on `90c501d0` · 4/4 tasks passed with both backends using the same configuration on all selected devices. The historical L1 totals are unchanged.

Retest on `2f78cfaa` · 9/18 tasks passed with both backends using the same configuration on all selected devices. Includes explicit settings and offline inference. The historical L1 totals are unchanged.

Retest on `c4d276d9` · 4/4 tasks passed with both backends using the same configuration on all selected devices. The historical L1 totals are unchanged.

Ordered by recommended implementation priority; complete the tasks above first.

[Support](support.en.md) · [Acceptance criteria](testing.en.md#acceptance-criteria)

<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 11 selected official nodes | Pinned Partially verified<br>f722430a retest 11/11 | jittor: 11/11 passed; torch: 11/11 passed | Remaining official tests and distributed workers |
| CUDA | 17 single-GPU and 6 dual-GPU nodes | Pinned Blocked<br>f722430a retest 20/23 | Pinned Jittor · 20 passed, 1 failed, 2 skipped | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

Selected CPU nodes: `python/ray/air/tests/test_torch_tensor_utils.py::test_move_tensors_to_device`, `python/ray/air/tests/test_torch_tensor_utils.py::test_move_invalid_batch_type`, `python/ray/train/tests/test_torch_checkpoint.py::test_from_state_dict`, `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_invalid_args`, `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_single_tensor`, `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_single_tensor_dtype`, `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_single_tensor_columns`, `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_multi_input`, `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_multi_input_single_dtype`, `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_multi_input_multi_dtype`, `python/ray/train/tests/test_torch_utils.py::test_contains_tensor`

<a id="unit-retest"></a>

### Upstream retest

Jittor [`f722430a`](https://github.com/Jittor/jittor/commit/f722430ac61e86be148e21aa013614264e88b157) · PyTorch `2.11.0+cu128` · Slurm `300983`

AMD EPYC 7763 64-Core Processor · 2 × NVIDIA GeForce RTX 4090 · driver 580.178.04

Counts show passes, failures and skips in that order. The pinned status is unchanged.

| Device | Jittor | PyTorch |
|---|---:|---:|
| CPU | 11 / 0 / 0 | 11 / 0 / 0 |
| CUDA × 1 | 14 / 1 / 2 | 15 / 0 / 2 |
| CUDA × 2 | 6 / 0 / 0 | 6 / 0 / 0 |

`python/ray/train/tests/test_gpu_auto_transfer.py::test_auto_transfer_data_from_host_to_device[cuda-True]` · `assert 0.15033599734306335 >= 27.97020721435547`

The timing assertion failed. A separate correctness check passed for all 30 outputs. Both backends skipped the same two Arrow cases listed below.

### CUDA

Only the pinned run determines support. The follow-up runs use the same selection.

| Run | Version | Outcome | Slurm |
|---|---|---|---|
| Pinned Jittor | `92efde5bfc62848c13f9512ad85567c223f8bb7d` | 20 passed, 1 failed, 2 skipped | 312910 |
| Native PyTorch | `2.11.0+cu128` | 21 passed, 0 failed, 2 skipped | 313010 |
| Previous Jittor pin | `0a23c2410cf3571e15200466b4caf4019f90d8cf` | 14 passed, 7 failed, 2 skipped | 232406, 232447 |
| Jittor retest | `747ac151baf7bb123c3bfea418c70473f6f62b81` | 20 passed, 1 failed, 2 skipped | 263590 |
| Previous PyTorch run | `2.11.0+cu128` | 20 passed, 1 failed, 2 skipped | 263590 |

**Failed calls**

- Pinned Jittor · `python/ray/train/tests/test_gpu_auto_transfer.py::test_auto_transfer_data_from_host_to_device[cuda-True]` · `assert 0.11961600184440613 >= 27.204639434814453`
- Previous Jittor pin · `python/ray/train/tests/test_gpu_auto_transfer.py::test_auto_transfer_data_from_host_to_device[cuda-True]` · `assert 0.3169998526573181 >= 27.446444146335125`
- Previous Jittor pin · `python/ray/train/tests/test_gpu.py::test_torch_prepare_model` · `TypeError: cannot pickle 'TorchNamespace' object`
- Previous Jittor pin · `python/ray/train/tests/test_gpu.py::test_torch_prepare_model_uses_device` · `TypeError: cannot pickle 'TorchNamespace' object`
- Previous Jittor pin · `python/ray/train/tests/test_gpu.py::test_torch_prepare_dataloader[LinearDataset]` · `ray.train.base_trainer.TrainingFailedError: The Ray Train run failed.`
- Previous Jittor pin · `python/ray/train/tests/test_gpu.py::test_torch_prepare_dataloader[LinearDatasetDict]` · `ray.train.base_trainer.TrainingFailedError: The Ray Train run failed.`
- Previous Jittor pin · `python/ray/train/tests/test_gpu.py::test_torch_prepare_dataloader[NonTensorDataset]` · `ray.train.base_trainer.TrainingFailedError: The Ray Train run failed.`
- Previous Jittor pin · `python/ray/train/tests/test_gpu.py::test_torch_fail_on_nccl_timeout` · `TypeError: cannot pickle 'TorchNamespace' object`
- Jittor retest · `python/ray/train/tests/test_gpu_auto_transfer.py::test_auto_transfer_data_from_host_to_device[cuda-True]` · `assert 0.3330239951610565 >= 29.812480926513672`
- Previous PyTorch run · `python/ray/train/tests/test_gpu.py::test_torch_fail_on_nccl_timeout` · `Failed: Timeout >180.0s`

**Skipped nodes**

- `python/ray/train/tests/test_iter_torch_batches_gpu.py::test_custom_batch_collate_fn[True-cuda:0-default-arrow]` · `Collate function not found for (arrow, default)`
- `python/ray/train/tests/test_iter_torch_batches_gpu.py::test_custom_batch_collate_fn[False-cuda:0-default-arrow]` · `Collate function not found for (arrow, default)`

NVIDIA GeForce RTX 4090 (2 GPUs) · Driver 580.178.04

NVIDIA GeForce RTX 4090 (2 GPUs) · Driver 580.178.04 · Slurm 263590

The pinned Jittor run and the retest failed the automatic transfer timing assertion. Each check validated device, dtype, shape and values for 30/30 outputs (10 manual, 10 with automatic transfer off, 10 on). Performance remains open.

[Node outcomes and report hashes](../support/results.json)

<a id="task-5bd94c415348"></a>

## Distributed PyTorch training basics

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `torch_quick_start.py`<br>`92efde5b` · torchvision `42603011` · local FashionMNIST<br>`2f78cfaa` · Representative<br>`2f78cfaa` · torchvision `42603011` · local FashionMNIST<br>L2/L3 · `92efde5b` · FashionMNIST, 64 images per worker · 4 workers · AMD EPYC 7763 64-Core Processor | Baseline L1 Fail<br>Pinned 92efde5b Pinned torchvision Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Pinned torchvision Pass<br>FP32 L2/L3 passed | Jittor Fail (`032296d6ea57`) · PyTorch Pass (`b200f068fe97`)<br>Jittor Pass (`abdb6cff0ef1`) · PyTorch Pass (`16d11fb7f09f`)<br>Jittor Fail (`1f21967df3e2`) · PyTorch Pass (`c95078b863f0`)<br>Jittor Pass (`7edb31a6890b`) · PyTorch Pass (`60e740f7d6dc`)<br>FP32 · 4.77e-07 / 8.2e-08 / 2.38e-07 · No restore in this path · `5f44a46e404e` · [Run comparison](quickstart.en.md#fashion)<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `torch_quick_start.py`<br>`92efde5b` · torchvision `42603011` · local FashionMNIST<br>`2f78cfaa` · Representative<br>`2f78cfaa` · torchvision `42603011` · local FashionMNIST<br>L2/L3 · `92efde5b` · FashionMNIST, 64 images per worker · 2 workers · NVIDIA GeForce RTX 4090 | Baseline L1 Fail<br>Pinned 92efde5b Pinned torchvision Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Pinned torchvision Pass<br>FP32 L2/L3 passed | Jittor Fail (`64287757e186`) · PyTorch Pass (`453c7b67e57c`)<br>Jittor Pass (`819ff86cae3c`) · PyTorch Pass (`30c91db33542`)<br>Jittor Fail (`8b8ceebc85be`) · PyTorch Pass (`5973f4cf1a52`)<br>Jittor Pass (`bba7e5cdb111`) · PyTorch Pass (`f82ae9ff2df5`)<br>FP32 · 4.47e-08 / 4.47e-08 / 2.38e-07 · No restore in this path · `087da79f5c34` · [Run comparison](quickstart.en.md#fashion)<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](quickstart.en.md#fashion) · `examples/train_fashion_mnist.py --example quickstart`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/torch_quick_start.py)

<a id="task-2c4f93f7e272"></a>

## Distributed image classification training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `torch_fashion_mnist_example.py`<br>`92efde5b` · torchvision `42603011` · local FashionMNIST<br>`2f78cfaa` · Representative<br>`2f78cfaa` · torchvision `42603011` · local FashionMNIST<br>L2/L3 · `92efde5b` · FashionMNIST, 16 images per worker, dropout off · 2 workers · AMD EPYC 7763 64-Core Processor | Baseline L1 Fail<br>Pinned 92efde5b Pinned torchvision Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Pinned torchvision Pass<br>FP32 L2/L3 passed | Jittor Fail (`76da2a00ce7f`) · PyTorch Pass (`db9bac6ae165`)<br>Jittor Pass (`6199744d1ea6`) · PyTorch Pass (`89fb1a1336be`)<br>Jittor Fail (`fcc5ab84b978`) · PyTorch Pass (`30d6bed53a02`)<br>Jittor Pass (`e771cbc93b8f`) · PyTorch Pass (`db42409139ca`)<br>FP32 · 2.38e-07 / 2.38e-07 / 2.38e-07 · No restore in this path · `6896f6eea6e0` · [Run comparison](quickstart.en.md#fashion)<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `torch_fashion_mnist_example.py`<br>`92efde5b` · torchvision `42603011` · local FashionMNIST<br>`2f78cfaa` · Representative<br>`2f78cfaa` · torchvision `42603011` · local FashionMNIST<br>L2/L3 · `92efde5b` · FashionMNIST, 16 images per worker, dropout off · 2 workers · NVIDIA GeForce RTX 4090 | Baseline L1 Fail<br>Pinned 92efde5b Pinned torchvision Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Pinned torchvision Pass<br>FP32 L2/L3 passed | Jittor Fail (`0ef0c3082f70`) · PyTorch Pass (`f44ce027a027`)<br>Jittor Pass (`ef7eccbcbf48`) · PyTorch Pass (`9163e69ff69a`)<br>Jittor Fail (`3fff2e14bdb2`) · PyTorch Pass (`dbbd368a5608`)<br>Jittor Pass (`34a56cd86bb5`) · PyTorch Pass (`1173116be12a`)<br>FP32 · 8.94e-08 / 8.94e-08 / 7.45e-08 · No restore in this path · `7db71f784d6e` · [Run comparison](quickstart.en.md#fashion)<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](quickstart.en.md#fashion) · `examples/train_fashion_mnist.py --example classification`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/torch_fashion_mnist_example.py)

<a id="task-54012e160ae1"></a>

## Hyperparameter tuning basics

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | `--smoke-test`, 10 trials, 5 reports each<br>L1 · `e05f8d44` · `tune_basic_example.py` | Pinned Partially verified<br>L1 Pass | L1 · jittor best `mean_loss=-7.08734297` · torch best `mean_loss=-7.08734297` · jittor `2d058f1933cc` · torch `8f2166c17140`<br>Jittor Pass (`12c096f46880`) · PyTorch Pass (`98579dbf4213`) | Model training and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/tune_basic_example.py)

<a id="task-b5fdc532326a"></a>

## PyTorch model tuning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `mnist_pytorch.py`<br>L2/L3 · `92efde5b` · One Tune trial, MNIST, batch 16 · 1 worker · x86_64 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`9576aba61e76`) · PyTorch Pass (`d4375742f627`)<br>FP32 · 4.77e-07 / 4.77e-07 / 5.96e-07 · No restore in this path · `5d7f6f884746` · [Run current configuration](training.en.md) · `mnist_pytorch`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `mnist_pytorch.py`<br>L2/L3 · `92efde5b` · One Tune trial, MNIST, batch 16 · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`3f00ad28e9c0`) · PyTorch Pass (`fd84ea760aeb`)<br>FP32 · 2.24e-08 / 4.47e-08 / 5.96e-08 · No restore in this path · `a1919861f0b9` · [Run current configuration](training.en.md) · `mnist_pytorch`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](offline-train.en.md) · `examples/tune_mnist.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/mnist_pytorch.py)

<a id="task-16f5a30fa9ea"></a>

## Distributed training with Tune

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tune_torch_regression_example.py`<br>L2/L3 · `92efde5b` · Even/odd split, 4 rows per worker, SGD · 2 workers · x86_64 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`3aab0514ab08`) · PyTorch Pass (`62536b442d58`)<br>FP32 · 1.19e-07 / 1.19e-07 / 4.47e-08 · Step 3 replayed from step 2 · `8731b38812d4` · [Run current configuration](training.en.md) · `tune_torch_regression_example`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `tune_torch_regression_example.py`<br>L2/L3 · `92efde5b` · Even/odd split, 4 rows per worker, SGD · 2 workers · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`e04b4b60a286`) · PyTorch Pass (`f126d6881ece`)<br>FP32 · 2.98e-08 / 1.49e-08 / 1.49e-08 · Step 3 replayed from step 2 · `f39cf342ca87` · [Run current configuration](training.en.md) · `tune_torch_regression_example`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](offline-train.en.md) · `examples/tune_regression.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/tune_torch_regression_example.py)

<a id="task-985bb70c8b7a"></a>

## Distributed Transformers training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `transformers_torch_trainer_basic.py`<br>`92efde5b` · Tiny BERT, synthetic text, two workers, three steps and a checkpoint<br>`2f78cfaa` · Tiny BERT, synthetic text, two workers, three steps and a checkpoint<br>L2/L3 · `92efde5b` · Tiny BERT, five classes, dropout off · 2 workers · x86_64 | Baseline L1 Fail<br>Pinned 92efde5b Tiny BERT Pass<br>2f78cfaa Tiny BERT Pass<br>FP32 L2/L3 passed | Jittor Fail (`f453450f8a72`) · PyTorch Pass (`8b8334fce235`)<br>Jittor Pass (`add5fc0ba160`) · PyTorch Pass (`8b8334fce235`)<br>Jittor Pass (`844a53f970b4`) · PyTorch Pass (`8b8334fce235`)<br>FP32 · 1.19e-07 / 1.49e-08 / 2.38e-07 · Model weights restored only · `12c2b3bda0c2` · [Run current configuration](training.en.md) · `transformers_torch_trainer_basic`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `transformers_torch_trainer_basic.py`<br>`92efde5b` · Tiny BERT, synthetic text, two workers, three steps and a checkpoint<br>`2f78cfaa` · Tiny BERT, synthetic text, two workers, three steps and a checkpoint<br>L2/L3 · `92efde5b` · Tiny BERT, five classes, dropout off · 2 workers · NVIDIA GeForce RTX 4090 | Baseline L1 Fail<br>Pinned 92efde5b Tiny BERT Pass<br>2f78cfaa Tiny BERT Pass<br>FP32 L2/L3 passed | Jittor Fail (`83167f4b0789`) · PyTorch Pass (`9e5c9ce6f516`)<br>Jittor Pass (`8132f04b2fe7`) · PyTorch Pass (`9e5c9ce6f516`)<br>Jittor Pass (`7733f2bcb5c7`) · PyTorch Pass (`9e5c9ce6f516`)<br>FP32 · 2.42e-08 / 3.82e-08 / 1.19e-07 · Model weights restored only · `51540d4cdc3a` · [Run current configuration](training.en.md) · `transformers_torch_trainer_basic`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](offline-train.en.md) · `examples/train_transformers.py`


[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/transformers)

<a id="task-2270a286ec5e"></a>

## Ray Data datasets and batch processing

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 4 CPUs, 1 Tune trial over `ray.data.range(10)`<br>L1 · `e05f8d44` · `key_concepts.py` | Pinned Partially verified<br>L1 Pass | L1 · both environments read each row 0–9 exactly once · jittor `3c84e86cda0c` · torch `a7937f354a09`<br>Jittor Pass (`578432308172`) · PyTorch Pass (`a56419ce246c`) | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/doc_code/key_concepts.py)

<a id="task-58152f42e8bf"></a>

## Data preprocessing and feature transforms

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | Official split, scaling, imputation, custom transform and concatenation examples<br>L1 · `e05f8d44` · `preprocessors.py` | Pinned Partially verified<br>L1 Pass | L1 · 9/9 checks in both environments · jittor `c5aecb9ebb0e` · torch `842b528c51a2`<br>Jittor Pass (`2d1800362db6`) · PyTorch Pass (`18936994bb44`) | XGBoost trainer section and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/doc_code/preprocessors.py)

<a id="task-3e8d19ef599a"></a>

## Serve deployment basics

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `quickstart.py` | L1 Pass | Jittor Pass (`d07427fe2c7d`) · PyTorch Pass (`f04d90b1f836`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/quickstart.py)

<a id="task-77297bf16356"></a>

## Transformers generation and translation serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `translator_example.py` | L1 Pass | Jittor Pass (`cb3dca3e2ecb`) · PyTorch Pass (`78fc2ffad829`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `translator_example.py` | L1 Pass | Jittor Pass (`983f884a9fec`) · PyTorch Pass (`81811bc0dd9c`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](workflows.en.md) · `examples/run_workflow.py translate`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/transformers_example.py)

<a id="task-d2161a2572e1"></a>

## Whisper speech-recognition serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `whisper_example.py` | L1 Pass† | Jittor Pass (`66b64fc93d76`) · PyTorch Pass (`d9dee123be13`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](workflows.en.md) · `examples/run_workflow.py whisper`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/whisper_example.py)

<a id="task-2c61083cfd99"></a>

## Dynamic request batching

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `batching_guide.py` | L1 Pass | Jittor Pass (`8bddd304a9ae`) · PyTorch Pass (`d7ea430cbe25`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/batching_guide.py)

<a id="task-acf30101121c"></a>

## Streaming generation serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `streaming_tutorial.py`<br>`92efde5b` · Tiny GPT-2, offline random weights, HTTP 200 and streamed response chunks, no quality check<br>`90c501d0` · Tiny GPT-2, offline random weights, HTTP 200 and streamed response chunks, no quality check<br>`2f78cfaa` · Tiny GPT-2, offline random weights, HTTP 200 and streamed response chunks, no quality check | Baseline L1 Pass<br>Pinned 92efde5b Tiny GPT-2 Pass<br>90c501d0 Tiny GPT-2 Pass<br>2f78cfaa Tiny GPT-2 Pass | Jittor Pass (`e9cd4f2b3c40`) · PyTorch Pass (`263e20e93217`)<br>Jittor Pass (`458fa9338e99`) · PyTorch Pass (`bebd12a322c7`)<br>Jittor Pass (`b067a27add8c`) · PyTorch Pass (`852d2d2ecc49`)<br>Jittor Pass (`14fa329c08c8`) · PyTorch Pass (`fa4d4cf3f8a9`) | Other configurations |
| CUDA | L1 · `e05f8d44` · `streaming_tutorial.py`<br>`92efde5b` · Tiny GPT-2, offline random weights, HTTP 200 and streamed response chunks, no quality check<br>`90c501d0` · Tiny GPT-2, offline random weights, HTTP 200 and streamed response chunks, no quality check<br>`2f78cfaa` · Tiny GPT-2, offline random weights, HTTP 200 and streamed response chunks, no quality check | Baseline L1 Fail<br>Pinned 92efde5b Tiny GPT-2 Pass<br>90c501d0 Tiny GPT-2 Pass<br>2f78cfaa Tiny GPT-2 Fail | Jittor Fail (`3b383c9006c3`) · PyTorch Pass (`f0b9a930e430`)<br>Jittor Pass (`05c9e0479e3f`) · PyTorch Pass (`652f636ce7c1`)<br>Jittor Pass (`6e74d15f56e6`) · PyTorch Pass (`0ba148be6600`)<br>Jittor Fail (`f65809b97395`) · PyTorch Pass (`a51731712d85`) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](workflows.en.md) · `examples/run_workflow.py stream`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/streaming_tutorial.py)

<a id="task-642d2e4e64d1"></a>

## Batch image classification

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `huggingface_vit_batch_prediction.ipynb` | L1 Pass | Jittor Pass (`bbd11efafc0a`) · PyTorch Pass (`767077ea19b8`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `huggingface_vit_batch_prediction.ipynb` | L1 Pass | Jittor Pass (`f13bd35f5ad4`) · PyTorch Pass (`de664fd3858f`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](ray-data-images.en.md) · `examples/ray_data_images.py classify`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/examples/pytorch_resnet_batch_prediction.ipynb)

<a id="task-714564f3dc09"></a>

## Batch object detection

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `batch_inference_object_detection.ipynb`<br>`92efde5b` · 4 synthetic images, random weights, resize 64, Jittor vision ops<br>`2f78cfaa` · 4 synthetic images, random weights, resize 64, Jittor vision ops | Baseline L1 Fail<br>Pinned 92efde5b Offline detection Pass<br>2f78cfaa Offline detection Pass | Jittor Fail (`1e77171ec52a`) · PyTorch Pass (`32c999dd4402`)<br>Jittor Pass (`1775a266d190`) · PyTorch Pass (`5d3c203a3a02`)<br>Jittor Pass (`12a022cdf800`) · PyTorch Pass (`15b21d0c3feb`) | Other configurations |
| CUDA | L1 · `e05f8d44` · `batch_inference_object_detection.ipynb`<br>`92efde5b` · 4 synthetic images, random weights, resize 64, Jittor vision ops<br>`2f78cfaa` · 4 synthetic images, random weights, resize 64, Jittor vision ops | Baseline L1 Fail<br>Pinned 92efde5b Offline detection Pass<br>2f78cfaa Offline detection Pass | Jittor Fail (`2d7ad01281d0`) · PyTorch Pass (`656c2518449b`)<br>Jittor Pass (`46618987707d`) · PyTorch Pass (`28f7decb2368`)<br>Jittor Pass (`75ee899758bb`) · PyTorch Pass (`101596a8d5ba`) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](quickstart.en.md#detection) · `examples/ray_data_detection.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/examples/batch_inference_object_detection.ipynb)

<a id="task-4f3a0203cd00"></a>

## vLLM text-generation serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `vllm_example.py` | L1 Blocked | Jittor Blocked (`27bf97ee03f3`) · PyTorch Blocked (`5b6bf1d0af8d`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/vllm_example.py)

<a id="task-1a331d320704"></a>

## Text-classification serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `distilbert.py`<br>`92efde5b` · Tiny DistilBERT, offline random weights, HTTP 200 and class label and score range, no quality check<br>`90c501d0` · Tiny DistilBERT, offline random weights, HTTP 200 and class label and score range, no quality check<br>`2f78cfaa` · Tiny DistilBERT, offline random weights, HTTP 200 and class label and score range, no quality check | Baseline L1 Pass<br>Pinned 92efde5b Tiny DistilBERT Pass<br>90c501d0 Tiny DistilBERT Pass<br>2f78cfaa Tiny DistilBERT Pass | Jittor Pass (`f6b78cefdffc`) · PyTorch Pass (`bd37f15b9228`)<br>Jittor Pass (`960e76084257`) · PyTorch Pass (`783594747bd2`)<br>Jittor Pass (`001e1173e4da`) · PyTorch Pass (`a458c666135a`)<br>Jittor Pass (`7d5385d311fb`) · PyTorch Pass (`2eb2582f8c4c`) | Other configurations |
| CUDA | L1 · `e05f8d44` · `distilbert.py`<br>`92efde5b` · Tiny DistilBERT, offline random weights, HTTP 200 and class label and score range, no quality check<br>`90c501d0` · Tiny DistilBERT, offline random weights, HTTP 200 and class label and score range, no quality check<br>`2f78cfaa` · Tiny DistilBERT, offline random weights, HTTP 200 and class label and score range, no quality check | Baseline L1 Fail<br>Pinned 92efde5b Tiny DistilBERT Pass<br>90c501d0 Tiny DistilBERT Pass<br>2f78cfaa Tiny DistilBERT Fail | Jittor Fail (`630f5f11f9d6`) · PyTorch Pass (`03a97b3b734d`)<br>Jittor Pass (`72d776cea0cb`) · PyTorch Pass (`1ae1e443a61a`)<br>Jittor Pass (`9960877bcf8f`) · PyTorch Pass (`6cf069a48afa`)<br>Jittor Fail (`5a21a7ff8d1e`) · PyTorch Pass (`d4069f9e5606`) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](workflows.en.md) · `examples/run_workflow.py sentiment`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/distilbert.py)

<a id="task-7c84f7a7ade7"></a>

## Image-classification serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `image_classifier_example.py` | L1 Pass | Jittor Pass (`40e4ab5f7122`) · PyTorch Pass (`b510cea6e2c7`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `image_classifier_example.py` | L1 Pass | Jittor Pass (`23b56c69260d`) · PyTorch Pass (`e4355c43d8eb`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](workflows.en.md) · `examples/run_workflow.py vision`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/resnet50_example.py)

<a id="task-c3f21dcec1dc"></a>

## Object-detection serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `object_detection.py` | L1 Blocked | Jittor Blocked (`1d695a37f862`) · PyTorch Blocked (`bc8ecc0484df`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/object_detection.py)

<a id="task-528fbb7f4a8e"></a>

## Image-generation serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `stable_diffusion.py` | L1 Fail | Jittor Fail (`d5f5cad89ebc`) · PyTorch Fail (`94367b6bd3d4`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/stable_diffusion.py)

<a id="task-9429675c2dfc"></a>

## Post-training policy inference

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `policy_inference_after_training.py` | L1 Pass | Jittor Pass (`dbacbf8bb038`) · PyTorch Pass (`91c3af4118e0`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/inference)

<a id="task-bd790ba3eef1"></a>

## ASHA tuning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `async_hyperband_example.py` | L1 Pass | Jittor Pass (`f44aafb9d053`) · PyTorch Pass (`201a6d46d0c0`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/async_hyperband_example.py)

<a id="task-8702accccfb5"></a>

## HyperBand scheduling

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `hyperband_example.py` | L1 Pass | Jittor Pass (`04db8baa747b`) · PyTorch Pass (`b7d9924d021e`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/hyperband_example.py)

<a id="task-db13fda39a04"></a>

## Optuna search

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `optuna_example.py` | L1 Pass | Jittor Pass (`c40c3c70962d`) · PyTorch Pass (`caebd33c57a7`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/optuna_example.py)

<a id="task-3e9de432c113"></a>

## HyperOpt conditional search

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `hyperopt_conditional_search_space_example.py` | L1 Pass | Jittor Pass (`adbb4ac254c3`) · PyTorch Pass (`7f3d54f1f183`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/hyperopt_conditional_search_space_example.py)

<a id="task-67d76eed050d"></a>

## Bayesian optimization

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `bayesopt_example.py` | L1 Pass | Jittor Pass (`016795bbed65`) · PyTorch Pass (`d9b499d3154e`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/bayesopt_example.py)

<a id="task-a924e3d86df8"></a>

## Ax search

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ax_example.py`<br>`92efde5b` · Ax search, 10 trials<br>`5683a577` · Ax search, 10 trials<br>`2f78cfaa` · Ax search, 10 trials<br>`c4d276d9` · Ax search, 10 trials | Baseline L1 Fail<br>Pinned 92efde5b Ax search Fail<br>5683a577 Ax search Fail<br>2f78cfaa Ax search Fail<br>c4d276d9 Ax search Pass | Jittor Fail (`3afe92b1dd4b`) · PyTorch Pass (`69ce2fb0f25b`)<br>Jittor Fail (`5c22a63ed4bd`) · PyTorch Pass (`1446bd55d733`)<br>Jittor Fail (`2e5bd748c6ad`) · PyTorch Pass (`a58c9f31a91c`)<br>Jittor Fail (`46e03e401c70`) · PyTorch Pass (`9b75426ee5cf`)<br>Jittor Pass (`016ca7667131`) · PyTorch Pass (`016ebaab145a`) | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/ax_example.py)

<a id="task-5371a6d2b070"></a>

## BOHB tuning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `bohb_example.py` | L1 Pass | Jittor Pass (`92674092dcc9`) · PyTorch Pass (`7bc2a1541f9d`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/bohb_example.py)

<a id="task-f26aa943f24e"></a>

## Nevergrad search

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `nevergrad_example.py` | L1 Pass | Jittor Pass (`516b4fd2c2a9`) · PyTorch Pass (`e922bb593041`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/nevergrad_example.py)

<a id="task-bd186b5f45aa"></a>

## Population-based training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pbt_example.py` | L1 Pass | Jittor Pass (`90adbcbef4f4`) · PyTorch Pass (`5e008af0cc55`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pbt_example.py)

<a id="task-c3050f68e51a"></a>

## Population-based bandits

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pb2_example.py` | L1 Pass | Jittor Pass (`b09af87e7597`) · PyTorch Pass (`e965fd77d8d8`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pb2_example.py)

<a id="task-7f855888ee85"></a>

## Tuning checkpoints

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_func_checkpointing.py` | L1 Pass | Jittor Pass (`ebc6884c0910`) · PyTorch Pass (`535352431b54`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/custom_func_checkpointing.py)

<a id="task-b9d6056900f8"></a>

## Tuning logging

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `logging_example.py` | L1 Pass | Jittor Pass (`66f3762bb812`) · PyTorch Pass (`0b33adec9da5`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/logging_example.py)

<a id="task-c23358f76fd4"></a>

## MLflow experiment tracking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `mlflow_example.py` | L1 Pass | Jittor Pass (`a048f89c52e6`) · PyTorch Pass (`9637ef7c44c5`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/mlflow_example.py)

<a id="task-119542a936e6"></a>

## Distributed training with Accelerate

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `accelerate_torch_trainer.py`<br>L2/L3 · `92efde5b` · Tiny BERT, binary classification, dropout off · 1 worker · x86_64 | L1 Pass<br>FP32 L2/L3 blocked | Jittor Pass (`2e559692ab85`) · PyTorch Pass (`5b1c0272c45d`)<br>FP32 · 1.63e-08 / 1.63e-08 / 2.21e-08 · Full-model save failed before restore · `ab6ea66dbe9e`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `accelerate_torch_trainer.py`<br>L2/L3 · `92efde5b` · Tiny BERT, binary classification, dropout off · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 blocked | Jittor Pass (`d3c3ad34fb9a`) · PyTorch Pass (`78985ec385c7`)<br>FP32 · 2.06e-08 / 2.05e-08 / 2.24e-08 · Full-model save failed before restore · `e9b1ebe096f6`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](workflows.en.md) · `examples/run_workflow.py accelerate`


[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/accelerate)

<a id="task-745ebfae204a"></a>

## Distributed training with DeepSpeed

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `deepspeed_torch_trainer.py` | L1 Blocked | Jittor Blocked (`6dba2fae67e8`) · PyTorch Pass (`4d5be021234c`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/deepspeed)

<a id="task-56691f8ee810"></a>

## Custom data sources

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_datasource_example.py` | L1 Pass | Jittor Pass (`a9205cd46a66`) · PyTorch Pass (`f3b6773bf0f3`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](ray-data-images.en.md) · `examples/ray_data_images.py roundtrip`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/doc_code/custom_datasource_example.py)

<a id="task-26df02d9899c"></a>

## WandB experiment tracking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `lightning_exp_tracking_wandb.py` | L1 Blocked | Jittor Blocked (`fa6affd85410`) · PyTorch Blocked (`b4db30594efb`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/lightning_exp_tracking_wandb.py)

<a id="task-f3a70e69fddc"></a>

## TensorBoard training monitoring

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `lightning_exp_tracking_tensorboard.py`<br>`92efde5b` · Lightning TensorBoard, two CPU workers, 5 epochs<br>`5683a577` · Lightning TensorBoard, two CPU workers, 5 epochs<br>`2f78cfaa` · Lightning TensorBoard, two CPU workers, 5 epochs<br>L2/L3 · `92efde5b` · Lightning 2.2.5, fixed samples and TensorBoard loss · 2 workers · x86_64 | Baseline L1 Fail<br>Pinned 92efde5b Two-worker training Pass<br>5683a577 Two-worker training Pass<br>2f78cfaa Two-worker training Fail<br>FP32 L2/L3 passed | Jittor Fail (`7aa8f9edca9f`) · PyTorch Pass (`9a21eae802eb`)<br>Jittor Pass (`ba23c85bbdc3`) · PyTorch Pass (`631d39d564f6`)<br>Jittor Pass (`1d074b285332`) · PyTorch Pass (`37920425fb6a`)<br>Jittor Fail (`da7dbf84ee01`) · PyTorch Pass (`228afb89e416`)<br>FP32 · 1.49e-08 / 3.63e-08 / 4.47e-08 · Model weights restored only · `c40aaafcc345` · [Run current configuration](training.en.md) · `lightning_exp_tracking_tensorboard`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](quickstart.en.md#lightning) · `examples/lightning_tensorboard.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/lightning_exp_tracking_tensorboard.py)

<a id="task-7266365922c5"></a>

## Comet experiment tracking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `lightning_exp_tracking_comet.py` | L1 Blocked | Jittor Blocked (`2e504413bd3f`) · PyTorch Blocked (`bc07d12bbdf3`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/lightning_exp_tracking_comet.py)

<a id="task-bf570eb990e9"></a>

## Custom distributed trainers

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_trainer.py`<br>L2/L3 · `92efde5b` · Three rows, linear model, original MSE broadcasting · 1 worker · x86_64 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`887751e76f3f`) · PyTorch Pass (`57efed85cf66`)<br>FP32 · 0 / 0 / 0 · No restore in this path · `af7522b32fdd` · [Run current configuration](training.en.md) · `custom_trainer`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/air/examples/custom_trainer.py)

<a id="task-a28e0448ef29"></a>

## Multiplexed model serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `multiplexed.py` | L1 Pass | Jittor Pass (`6961373a70dc`) · PyTorch Pass (`0fa9b84762c1`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](workflows.en.md) · `examples/run_workflow.py multiplex`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/multiplexed.py)

<a id="task-8a8448f3fa48"></a>

## FastAPI service integration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `fastapi_example.py` | L1 Pass | Jittor Pass (`baee1ee87fa0`) · PyTorch Pass (`a722728096c9`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/fastapi_example.py)

<a id="task-3e4462c37adc"></a>

## Gradio interactive serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `gradio-integration.py` | L1 Pass | Jittor Pass (`c5bf0e8e78e1`) · PyTorch Pass (`ef17a5db59ef`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](workflows.en.md) · `examples/run_workflow.py gradio`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/gradio-integration.py)

<a id="task-69edc79509b5"></a>

## HTTP request and connection handling

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `http_guide.py` | L1 Pass | Jittor Pass (`f7f2b84b141c`) · PyTorch Pass (`b0144361f81d`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/http_guide/http_guide.py)

<a id="task-c27e5c6053b5"></a>

## HTTP response streaming

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `streaming_example.py` | L1 Pass | Jittor Pass (`f0c6ec1e26ea`) · PyTorch Pass (`05a6f19baeca`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/http_guide/streaming_example.py)

<a id="task-20da4925ba18"></a>

## WebSocket serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `websockets_example.py` | L1 Pass | Jittor Pass (`73b532777ef9`) · PyTorch Pass (`02d207b70560`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/http_guide/websockets_example.py)

<a id="task-1e30dd945e2e"></a>

## gRPC serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `grpc_guide.py` | L1 Pass | Jittor Pass (`e9dc100ccf3d`) · PyTorch Pass (`f9f720c95886`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](workflows.en.md) · `examples/run_workflow.py protobuf`


[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/grpc_proxy)

<a id="task-f780e03546c2"></a>

## Composed model services

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `chaining_example.py` | L1 Pass | Jittor Pass (`1b6f170014e5`) · PyTorch Pass (`7b9850ec9e32`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/model_composition)

<a id="task-29463e4de389"></a>

## Parameterized serving applications

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `app_builder.py` | L1 Pass | Jittor Pass (`f4d46401e617`) · PyTorch Pass (`9fe52c853824`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/app_builder.py)

<a id="task-0fa7526b929d"></a>

## Deployment configuration and updates

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `model_deployment.py` | L1 Pass | Jittor Pass (`090db81d9399`) · PyTorch Pass (`f1d79c2dc65f`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/configure_serve_deployment)

<a id="task-c9287a09ecca"></a>

## Model-serving autoscaling

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `autoscale_model_comp_example.py` | L1 Pass | Jittor Pass (`8d57fb41c48c`) · PyTorch Pass (`9f3abc7a114f`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/autoscale_model_comp_example.py)

<a id="task-bf046db62fa8"></a>

## Custom request routing

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_request_router_app.py` | L1 Pass | Jittor Pass (`df35bc097779`) · PyTorch Pass (`b0336fdf1dc8`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/custom_request_router_app.py)

<a id="task-ad0d28d40395"></a>

## Serving load shedding

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `load_shedding.py` | L1 Pass | Jittor Pass (`f43b31686590`) · PyTorch Pass (`c86d1e0a1f1b`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/load_shedding.py)

<a id="task-a3e46eb209aa"></a>

## Request concurrency and timeout management

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `requests_best_practices.py` | L1 Pass | Jittor Pass (`604b76840d81`) · PyTorch Pass (`6b3f6d25c60d`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/requests_best_practices.py)

<a id="task-17d61160702f"></a>

## Service fault recovery

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `sleepy_pid.py` | L1 Pass | Jittor Pass (`97e5ba4f7d75`) · PyTorch Pass (`bbb88b9cdc55`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](workflows.en.md) · `examples/run_workflow.py redeploy`


[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/fault_tolerance)

<a id="task-a4305125dd32"></a>

## Serving logs and metrics

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_metric_snippet.py` | L1 Pass | Jittor Pass (`4e35d33638a6`) · PyTorch Pass (`184d066f359f`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/monitoring)

<a id="task-174bff2acf45"></a>

## Deployment dependency isolation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `varying_deps.py` | L1 Pass | Jittor Pass (`3b9085f35ee2`) · PyTorch Pass (`3b00df350178`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/varying_deps.py)

<a id="task-039bbc9f919e"></a>

## Production text-classification deployment

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `text_ml.py` | L1 Pass | Jittor Pass (`abe94ce4557b`) · PyTorch Pass (`1b27a86ca077`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `text_ml.py` | L1 Pass | Jittor Pass (`6fd821ca7cca`) · PyTorch Pass (`44535c0487f9`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](workflows.en.md) · `examples/run_workflow.py summarize`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/production_guide/text_ml.py)

<a id="task-26ecfe79692e"></a>

## Remote tuning with Ray Client

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `run_tune.py` | L1 Fail | Jittor Fail (`665125871f93`) · PyTorch Fail (`b484484f1ec8`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/util/client/examples/run_tune.py)

<a id="task-5d51496fd1c1"></a>

## RL training metrics

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_metrics_in_algorithm_training_step.py`<br>L2/L3 · `92efde5b` · VPG · 10 episodes · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`df98df89dfeb`) · PyTorch Pass (`09e48f596fec`)<br>FP32 · 1.19e-07 / 1.19e-07 / 9.54e-07 · No restore in this path · `6e4ae2a24bf9` · [Run current configuration](training.en.md) · `custom_metrics_in_algorithm_training_step`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `custom_metrics_in_algorithm_training_step.py`<br>L2/L3 · `92efde5b` · VPG · 10 episodes · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`87c08b407adf`) · PyTorch Pass (`46c5d2aa9823`)<br>FP32 · 9.54e-07 / 1.19e-07 / 2.38e-07 · No restore in this path · `2593ca2f81a2` · [Run current configuration](training.en.md) · `custom_metrics_in_algorithm_training_step`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/metrics)

<a id="task-afc1fb2bfc9b"></a>

## Policy checkpoint saving and restoration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `checkpoint_by_custom_criteria.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, three iterations, restores 1 · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2 passed, L3 mismatch<br>FP64 L2/L3 passed | Jittor Pass (`dfaf847b72af`) · PyTorch Pass (`6f5bdd7064fa`)<br>FP32 · 2.02e-05 / 2.02e-05 / 2.02e-05 · Model weights restored only · `de1139e9648f` · [Run current configuration](training.en.md) · `checkpoint_by_custom_criteria` · step 1 `updated/encoder.actor_encoder.net.mlp.2.weight`<br>FP64 · 4.27e-15 / 5e-11 / 4.28e-15 · Weights restored via Ray’s FP32 conversion · `adf4cc8b1f7e` · [Run current configuration](training.en.md) · `checkpoint_by_custom_criteria` · max absolute restore error 2.81e-08<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/checkpoints/continue_training_from_checkpoint.py)

<a id="task-a180813c0424"></a>

## Policy model export

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `onnx_torch_lstm.py` | L1 Fail | Jittor Fail (`69ddd018a97f`) · PyTorch Fail (`8f5de9be7e1d`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/checkpoints/cartpole_dqn_export.py)

<a id="task-6e3704a828fc"></a>

## Custom Gym environments

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_gym_env.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`c5b5abdbb272`) · PyTorch Pass (`61c2272bbe8a`)<br>FP32 · 2.98e-07 / 2.83e-07 / 2.38e-07 · No restore in this path · `cc06b84edb9b` · [Run current configuration](training.en.md) · `custom_gym_env`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `custom_gym_env.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`ddc3af96d069`) · PyTorch Pass (`4f9af2f6c02e`)<br>FP32 · 1.66e-07 / 3.07e-07 / 3.56e-07 · No restore in this path · `22d05ee44c55` · [Run current configuration](training.en.md) · `custom_gym_env`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/custom_gym_env.py)

<a id="task-7929d77180bd"></a>

## Environment rendering and recording

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `env_rendering_and_recording.py`<br>L2/L3 · `92efde5b` · PPO · 128 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 (original batch) L2/L3 passed<br>FP64 (original batch) L2/L3 passed<br>FP32 (seeded reset) L2 passed, L3 mismatch<br>FP64 (seeded reset) L2/L3 passed | Jittor Pass (`7a2e94bf6f49`) · PyTorch Pass (`5525594040ec`)<br>FP32 (original batch) · 9.54e-07 / 2.38e-07 / 9.54e-07 · No restore in this path · `ecfd53f8790e` · [Run current configuration](training.en.md) · `env_rendering_and_recording`<br>FP64 (original batch) · 1.78e-15 / 5e-16 / 3.39e-09 · No restore in this path · `ef9cc948429c` · [Run current configuration](training.en.md) · `env_rendering_and_recording`<br>FP32 (seeded reset) · 1.25e-06 / 1.25e-06 / 1.25e-06 · No restore in this path · `963460ac7ae9` · [Run current configuration](training.en.md) · `env_rendering_and_recording` · step 1 `updated/encoder.actor_encoder.net.mlp.2.weight`<br>FP64 (seeded reset) · 1.36e-14 / 1.36e-14 / 9.48e-10 · No restore in this path · `eef501b176c4` · [Run current configuration](training.en.md) · `env_rendering_and_recording`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `env_rendering_and_recording.py`<br>L2/L3 · `92efde5b` · PPO · 128 env steps · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 (original batch) L2 passed, L3 mismatch<br>FP64 (original batch) L2/L3 passed<br>FP32 (seeded reset) L2 passed, L3 mismatch<br>FP64 (seeded reset) L2/L3 passed | Jittor Pass (`d036b73732ae`) · PyTorch Pass (`73cf292d2eea`)<br>FP32 (original batch) · 2.14e-06 / 2.16e-06 / 2.16e-06 · No restore in this path · `dd1a2f6aac45` · [Run current configuration](training.en.md) · `env_rendering_and_recording` · step 1 `updated/encoder.actor_encoder.net.mlp.0.weight`<br>FP64 (original batch) · 1.3e-15 / 1.31e-15 / 4.37e-09 · No restore in this path · `f6e69c839a4c` · [Run current configuration](training.en.md) · `env_rendering_and_recording`<br>FP32 (seeded reset) · 1.65e-06 / 1.65e-06 / 1.65e-06 · No restore in this path · `069cf55b9dca` · [Run current configuration](training.en.md) · `env_rendering_and_recording` · step 1 `updated/encoder.actor_encoder.net.mlp.2.weight`<br>FP64 (seeded reset) · 7.15e-15 / 7.15e-15 / 9.48e-10 · No restore in this path · `b969a1750091` · [Run current configuration](training.en.md) · `env_rendering_and_recording`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/env_rendering_and_recording.py)

<a id="task-620d973022ef"></a>

## Asynchronous environment vectorization

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `async_gym_env_vectorization.py`<br>L2/L3 · `92efde5b` · PPO · 128 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`02454b6613ce`) · PyTorch Pass (`ec20275ed7db`)<br>FP32 · 9.54e-07 / 2.53e-07 / 9.54e-07 · No restore in this path · `0c3c658ae851` · [Run current configuration](training.en.md) · `async_gym_env_vectorization`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `async_gym_env_vectorization.py`<br>L2/L3 · `92efde5b` · PPO · 128 env steps · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`9a3b816714cf`) · PyTorch Pass (`2e6e075a5c60`)<br>FP32 · 5.96e-08 / 1.19e-07 / 6.01e-08 · No restore in this path · `93541762cba1` · [Run current configuration](training.en.md) · `async_gym_env_vectorization`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/async_gym_env_vectorization.py)

<a id="task-7a6b4ae8d0c5"></a>

## Multi-agent environment action scheduling

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `agents_act_in_sequence.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`5b9400c5da9e`) · PyTorch Pass (`6ffcb1f03061`)<br>FP32 · 4.77e-07 / 9.54e-07 / 9.54e-07 · No restore in this path · `0d7ba3f01187` · [Run current configuration](training.en.md) · `agents_act_in_sequence`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `agents_act_in_sequence.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`f254aa4a130a`) · PyTorch Pass (`910da7acad47`)<br>FP32 · 1.91e-06 / 9.54e-07 / 9.54e-07 · No restore in this path · `5a0a6166997d` · [Run current configuration](training.en.md) · `agents_act_in_sequence`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/agents_act_in_sequence.py)

<a id="task-5cbd1b407e2d"></a>

## Protobuf observation spaces

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `env_w_protobuf_observations.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`3ca4abb9a996`) · PyTorch Pass (`f2d6aa0e6933`)<br>FP32 · 9.54e-07 / 9.54e-07 / 9.54e-07 · No restore in this path · `559ffe65b66a` · [Run current configuration](training.en.md) · `env_w_protobuf_observations`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `env_w_protobuf_observations.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`948dedcbbc5b`) · PyTorch Pass (`038360ab4da0`)<br>FP32 · 9.54e-07 / 9.54e-07 / 1.19e-07 · No restore in this path · `d4067792e1ab` · [Run current configuration](training.en.md) · `env_w_protobuf_observations`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/env_w_protobuf_observations.py)

<a id="task-1e596e93c0cb"></a>

## External environment TCP integration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `env_connecting_to_rllib_w_tcp_client.py` | L1 Incomplete | Jittor Incomplete (`39cbebe25235`) · PyTorch Incomplete (`3e73756b6107`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `env_connecting_to_rllib_w_tcp_client.py` | L1 Incomplete | Jittor Incomplete (`03bf7776400c`) · PyTorch Incomplete (`1e9f34b17670`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/env_connecting_to_rllib_w_tcp_client.py)

<a id="task-7716848d945d"></a>

## Unity3D simulation integration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `unity3d_env_local.py` | L1 Blocked | Jittor Blocked (`6409a1e91015`) · PyTorch Blocked (`013a502d83f6`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/unity3d_env_local.py)

<a id="task-3c3e5ca4c072"></a>

## Bandit recommendation environment

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `bandit_envs_recommender_system.py` | L1 Pass | Jittor Pass (`a378356338f2`) · PyTorch Pass (`3ec28178856c`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/classes/multi_agent/bandit_envs_recommender_system.py)

<a id="task-d873f1bc23de"></a>

## Custom policy networks

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_lstm_rl_module.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 (original batch) L2 passed, L3 mismatch<br>FP64 (original batch) L2/L3 passed<br>FP32 (seeded reset) L2/L3 passed<br>FP64 (seeded reset) L2/L3 passed | Jittor Pass (`9bca3e660e05`) · PyTorch Pass (`ebe27e7063b7`)<br>FP32 (original batch) · 1.55e-06 / 1.56e-06 / 1.56e-06 · No restore in this path · `9634e6544d19` · [Run current configuration](training.en.md) · `custom_lstm_rl_module` · step 1 `updated/_fc_net.0.weight`<br>FP64 (original batch) · 2.16e-15 / 2.19e-15 / 2.2e-15 · No restore in this path · `166ccc90a079` · [Run current configuration](training.en.md) · `custom_lstm_rl_module`<br>FP32 (seeded reset) · 9.54e-07 / 5.03e-07 / 5.03e-07 · No restore in this path · `8986ba788d82` · [Run current configuration](training.en.md) · `custom_lstm_rl_module`<br>FP64 (seeded reset) · 1.78e-15 / 6.18e-16 / 6.42e-16 · No restore in this path · `aeb6472ed48b` · [Run current configuration](training.en.md) · `custom_lstm_rl_module`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `custom_lstm_rl_module.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2 passed, L3 mismatch<br>FP64 L2/L3 passed | Jittor Pass (`a1b87dbd6bc9`) · PyTorch Pass (`b3ad159ca1ce`)<br>FP32 · 1.76e-06 / 1.76e-06 / 1.76e-06 · No restore in this path · `fa9611cd2413` · [Run current configuration](training.en.md) · `custom_lstm_rl_module` · step 1 `updated/_fc_net.0.weight`<br>FP64 · 3.3e-15 / 3.31e-15 / 3.31e-15 · No restore in this path · `364f8d8b6327` · [Run current configuration](training.en.md) · `custom_lstm_rl_module`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/custom_cnn_rl_module.py)

<a id="task-1a8692e0bc24"></a>

## Policy action masking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `action_masking_rl_module.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Pass<br>FP32 L2/L3 passed | Jittor Fail (`e523fc2947fe`) · PyTorch Pass (`e57f8704b271`)<br>Jittor Pass (`f2e190da6653`) · PyTorch Pass (`1fa1b3c901ed`)<br>Jittor Fail (`c6afa07fdfc1`) · PyTorch Pass (`bed537d53983`)<br>Jittor Pass (`b6a499096503`) · PyTorch Pass (`db8bf3fd5c58`)<br>FP32 · 4.77e-07 / 4.77e-07 / 4.77e-07 · No restore in this path · `1fdba3b4283f` · [Run current configuration](training.en.md) · `action_masking_rl_module`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `action_masking_rl_module.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · NVIDIA GeForce RTX 4090 | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Pass<br>FP32 L2/L3 passed | Jittor Fail (`70c2b947084e`) · PyTorch Pass (`cdcd8fcd811d`)<br>Jittor Pass (`ed4235f3f083`) · PyTorch Pass (`e13547465941`)<br>Jittor Fail (`622284f9b3c5`) · PyTorch Pass (`c5d2356a6c39`)<br>Jittor Pass (`84b6e755df63`) · PyTorch Pass (`e949eb01934d`)<br>FP32 · 4.77e-07 / 4.77e-07 / 4.77e-07 · No restore in this path · `4066d62ea60a` · [Run current configuration](training.en.md) · `action_masking_rl_module`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](rllib-config.en.md#activations) · `action_masking_rl_module.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/action_masking_rl_module.py)

<a id="task-42257cdb709f"></a>

## Policy module API migration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `migrate_modelv2_to_new_api_stack_by_config.py`<br>`92efde5b` · Policy migration, return threshold 350<br>`5683a577` · Policy migration, return threshold 350<br>`2f78cfaa` · Policy migration, return threshold 350<br>`c4d276d9` · Policy migration, return threshold 350<br>L2/L3 · `c4d276d9` · PPO · 64 env steps, three iterations, ModelV2 recurrent state · 1 worker · AMD EPYC 7763 64-Core Processor | Baseline L1 Fail<br>Pinned 92efde5b Policy migration Fail<br>5683a577 Policy migration Fail<br>2f78cfaa Policy migration Fail<br>c4d276d9 Policy migration Pass<br>FP32 (native default) L2 passed, L3 mismatch<br>FP32 (native oneDNN off) L2/L3 passed | Jittor Fail (`9482ef856d99`) · PyTorch Pass (`08ea24a78083`)<br>Jittor Fail (`ae03408dd5fb`) · PyTorch Pass (`0d7873f1edb0`)<br>Jittor Fail (`efc5c71b333e`) · PyTorch Pass (`32d5bbade7d1`)<br>Jittor Fail (`db25d1512c13`) · PyTorch Pass (`f437ccb86875`)<br>Jittor Pass (`3a9e031efb8f`) · PyTorch Pass (`a81e8a3b2310`)<br>FP32 (native default) · 1.29e-06 / 1.31e-06 / 1.31e-06 · No restore in this path · `2ad5d899d9e2` · [Run current configuration](training.en.md) · `migrate_modelv2_to_new_api_stack_by_config` · step 1 `updated/_model_v2.lstm.weight_ih_l0`<br>FP32 (native oneDNN off) · 9.59e-07 / 9.72e-07 / 9.72e-07 · No restore in this path · `e112187b1b6a` · [Run current configuration](training.en.md) · `migrate_modelv2_to_new_api_stack_by_config`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/migrate_modelv2_to_new_api_stack_by_config.py)

<a id="task-abbfad5799f4"></a>

## Policy pretraining and multi-agent transfer

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pretraining_single_agent_training_multi_agent.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, single-policy weights transferred to two-policy training · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`89cb95a30a7f`) · PyTorch Pass (`df1617aee951`)<br>FP32 · 9.54e-07 / 9.54e-07 / 9.54e-07 · Model weights restored only · `22125ed2c8be` · [Run current configuration](training.en.md) · `pretraining_single_agent_training_multi_agent`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/pretraining_single_agent_training_multi_agent.py)

<a id="task-4acc5348affb"></a>

## Custom observation preprocessing

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `single_agent_observation_preprocessor.py`<br>`92efde5b` · Representative<br>`90c501d0` · Representative<br>`2f78cfaa` · Representative<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | Baseline L1 Fail<br>Pinned 92efde5b Representative Pass<br>90c501d0 Representative Pass<br>2f78cfaa Representative Fail<br>FP32 (original batch) L2/L3 passed<br>FP32 (fresh rollout) L2 passed, L3 mismatch<br>FP32 (seeded reset) L2/L3 passed | Jittor Fail (`f8b9b9f7887c`) · PyTorch Pass (`313feb7fcdda`)<br>Jittor Pass (`67b5fdebabdf`) · PyTorch Pass (`e20c7aa4ac5a`)<br>Jittor Pass (`fc1d9574054e`) · PyTorch Pass (`6d3f9fa228cf`)<br>Jittor Fail (`3a6be50d3546`) · PyTorch Pass (`ddd77d5ab75c`)<br>FP32 (original batch) · 1.48e-06 / 1.48e-06 / 1.48e-06 · No restore in this path · `4ec68636fe8a` · [Run current configuration](training.en.md) · `single_agent_observation_preprocessor`<br>FP32 (fresh rollout) · 2.45e-06 / 2.45e-06 / 2.45e-06 · No restore in this path · `c98faffe94f9` · [Run current configuration](training.en.md) · `single_agent_observation_preprocessor` · step 1 `updated/encoder.encoder.tokenizer.net.mlp.2.weight`<br>FP32 (seeded reset) · 9.54e-07 / 6.23e-07 / 6.24e-07 · No restore in this path · `f21d42ff5c09` · [Run current configuration](training.en.md) · `single_agent_observation_preprocessor`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `single_agent_observation_preprocessor.py`<br>`92efde5b` · Representative<br>`90c501d0` · Representative<br>`2f78cfaa` · Representative<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · NVIDIA GeForce RTX 4090 | Baseline L1 Fail<br>Pinned 92efde5b Representative Pass<br>90c501d0 Representative Pass<br>2f78cfaa Representative Fail<br>FP32 L2/L3 passed | Jittor Fail (`4b144e480c4f`) · PyTorch Pass (`74b2327c6992`)<br>Jittor Pass (`de2c42d32140`) · PyTorch Pass (`d4cb8f1a35df`)<br>Jittor Pass (`4a45163c9eaf`) · PyTorch Pass (`115ab7790113`)<br>Jittor Fail (`8512003a2957`) · PyTorch Pass (`1698623b231a`)<br>FP32 · 7.15e-07 / 7.15e-07 / 7.15e-07 · No restore in this path · `3b7946b79372` · [Run current configuration](training.en.md) · `single_agent_observation_preprocessor`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/single_agent_observation_preprocessor.py)

<a id="task-ac76fdc4b5cb"></a>

## Dictionary observation flattening

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `flatten_observations_dict_space.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`0048618998a9`) · PyTorch Pass (`eed3416285e4`)<br>FP32 · 1.19e-07 / 1.19e-07 / 1.19e-07 · No restore in this path · `7df91c704b2a` · [Run current configuration](training.en.md) · `flatten_observations_dict_space`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `flatten_observations_dict_space.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`2d211df7eaea`) · PyTorch Pass (`13fb76247680`)<br>FP32 · 5.96e-08 / 5.96e-08 / 9.54e-07 · No restore in this path · `da42f6bd42a8` · [Run current configuration](training.en.md) · `flatten_observations_dict_space`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/flatten_observations_dict_space.py)

<a id="task-dc308a3b7848"></a>

## Observation frame stacking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `frame_stacking.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Pass<br>FP32 L2/L3 passed | Jittor Fail (`0d8d3d14b879`) · PyTorch Pass (`a83c740b9731`)<br>Jittor Pass (`25a383f4b67b`) · PyTorch Pass (`6c8bfaf308d7`)<br>Jittor Fail (`7aec72b443b9`) · PyTorch Pass (`9388b645316c`)<br>Jittor Pass (`76d305fac5ce`) · PyTorch Pass (`9df162b845fb`)<br>FP32 · 7.1e-07 / 7.1e-07 / 7.1e-07 · No restore in this path · `c5b782c0755e` · [Run current configuration](training.en.md) · `frame_stacking`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `frame_stacking.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · NVIDIA GeForce RTX 4090 | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Pass<br>FP32 L2/L3 passed | Jittor Fail (`d18d36507f04`) · PyTorch Pass (`785515d9d6ff`)<br>Jittor Pass (`ecad70c46331`) · PyTorch Pass (`dc6b49b64232`)<br>Jittor Fail (`5b78366e230e`) · PyTorch Pass (`ac09aa035edd`)<br>Jittor Pass (`b932f90a85d2`) · PyTorch Pass (`805f151f2fc9`)<br>FP32 · 4.08e-07 / 4.19e-07 / 4.23e-07 · No restore in this path · `2bf2fa4fedaf` · [Run current configuration](training.en.md) · `frame_stacking`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](rllib-config.en.md#activations) · `frame_stacking.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/frame_stacking.py)

<a id="task-3841760fff69"></a>

## Observation normalization

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `mean_std_filtering.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Pass<br>FP32 L2/L3 passed | Jittor Fail (`c5f66332a56e`) · PyTorch Pass (`5af8877e41f9`)<br>Jittor Pass (`9c60b0b1db1c`) · PyTorch Pass (`a9110a312c63`)<br>Jittor Fail (`f1ea6f926eea`) · PyTorch Pass (`1fabd4dc266e`)<br>Jittor Pass (`238a71c14fc5`) · PyTorch Pass (`1879efac3af0`)<br>FP32 · 1.42e-06 / 1.42e-06 / 1.42e-06 · No restore in this path · `eb8bf69bdac2` · [Run current configuration](training.en.md) · `mean_std_filtering`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `mean_std_filtering.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · NVIDIA GeForce RTX 4090 | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Pass<br>FP32 L2/L3 passed | Jittor Fail (`3dfd73a47dec`) · PyTorch Pass (`cf1fefcff2d5`)<br>Jittor Pass (`57e87ee14cc4`) · PyTorch Pass (`03cace0344dc`)<br>Jittor Fail (`98af2102050d`) · PyTorch Pass (`d666d2bab8e6`)<br>Jittor Pass (`c6a9e6750850`) · PyTorch Pass (`7f0268c1ab12`)<br>FP32 · 2.31e-07 / 2.53e-07 / 2.61e-07 · No restore in this path · `9b719a2e6c45` · [Run current configuration](training.en.md) · `mean_std_filtering`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](rllib-config.en.md#activations) · `mean_std_filtering.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/mean_std_filtering.py)

<a id="task-b736c79bfa12"></a>

## Previous actions and rewards

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `prev_actions_prev_rewards.py`<br>`92efde5b` · Representative<br>`90c501d0` · Representative<br>`2f78cfaa` · Representative<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | Baseline L1 Fail<br>Pinned 92efde5b Representative Pass<br>90c501d0 Representative Pass<br>2f78cfaa Representative Fail<br>FP32 L2/L3 passed | Jittor Fail (`2feddcdb8121`) · PyTorch Pass (`2e7f4f79b779`)<br>Jittor Pass (`a9cf497b50af`) · PyTorch Pass (`6981b4fb600d`)<br>Jittor Pass (`dfb349ec0d79`) · PyTorch Pass (`a055b34f7c57`)<br>Jittor Fail (`1a93b78573a1`) · PyTorch Pass (`4beafedae740`)<br>FP32 · 9.54e-07 / 9.54e-07 / 9.54e-07 · No restore in this path · `36bd68218491` · [Run current configuration](training.en.md) · `prev_actions_prev_rewards`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `prev_actions_prev_rewards.py`<br>`92efde5b` · Representative<br>`90c501d0` · Representative<br>`2f78cfaa` · Representative<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · NVIDIA GeForce RTX 4090 | Baseline L1 Fail<br>Pinned 92efde5b Representative Pass<br>90c501d0 Representative Pass<br>2f78cfaa Representative Fail<br>FP32 L2/L3 passed | Jittor Fail (`37a6ada63c2f`) · PyTorch Pass (`7f6249cc4ee1`)<br>Jittor Pass (`f483669ca478`) · PyTorch Pass (`b74eed4bab7c`)<br>Jittor Pass (`2add00e92877`) · PyTorch Pass (`2dd8331259f0`)<br>Jittor Fail (`21bb903667ee`) · PyTorch Pass (`7a4214a9c140`)<br>FP32 · 1.64e-07 / 1.64e-07 / 1.64e-07 · No restore in this path · `a3702e0e9c17` · [Run current configuration](training.en.md) · `prev_actions_prev_rewards`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/prev_actions_prev_rewards.py)

<a id="task-b103b2b57d27"></a>

## Custom policy evaluation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_evaluation.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, three iterations, two evaluation workers · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`e17a764c4138`) · PyTorch Pass (`71259dc2f69d`)<br>FP32 · 3.82e-07 / 4.38e-07 / 4.54e-07 · No restore in this path · `4ce89b830df7` · [Run current configuration](training.en.md) · `custom_evaluation`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `custom_evaluation.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, three iterations, two evaluation workers · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`bc8a43008021`) · PyTorch Pass (`a1c96d970cd4`)<br>FP32 · 4.01e-07 / 4.54e-07 / 4.65e-07 · No restore in this path · `92756010250c` · [Run current configuration](training.en.md) · `custom_evaluation`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/evaluation/custom_evaluation.py)

<a id="task-7ea2466117c4"></a>

## Evaluation parallel to training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `evaluation_parallel_to_training.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, three iterations, two evaluation workers, 4 evaluation episodes per iteration · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`421a7289424d`) · PyTorch Pass (`b03d803d90cb`)<br>FP32 · 9.54e-07 / 9.54e-07 / 2.38e-07 · No restore in this path · `85183eb988b1` · [Run current configuration](training.en.md) · `evaluation_parallel_to_training`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `evaluation_parallel_to_training.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, three iterations, two evaluation workers, 4–9 evaluation episodes per iteration · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`11b640e18f34`) · PyTorch Pass (`bbe72cc40888`)<br>FP32 · 2.34e-07 / 5.31e-07 / 6.12e-07 · No restore in this path · `f0a601300ef8` · [Run current configuration](training.en.md) · `evaluation_parallel_to_training`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/evaluation/evaluation_parallel_to_training.py)

<a id="task-626eb7bffacd"></a>

## Deterministic sampling and debugging

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `deterministic_sampling_and_training.py` | L1 Fail | Jittor Fail (`a0da276fe3ca`) · PyTorch Pass (`b1fdb6fc4141`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `deterministic_sampling_and_training.py` | L1 Pass | Jittor Pass (`83a2bdbc174b`) · PyTorch Pass (`ccbd478faec8`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/debugging)

<a id="task-2ee1b30e6bfd"></a>

## PPO module loading

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ppo_load_rl_modules.py` | L1 Fail | Jittor Fail (`41a7886f15ce`) · PyTorch Fail (`c6a7e8c8f6d5`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/ppo_load_rl_modules.py)

<a id="task-fc40a931c29b"></a>

## Custom PPO loss

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ppo_with_custom_loss_fn.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, three iterations · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2 passed, L3 mismatch<br>FP64 L2/L3 passed | Jittor Pass (`a49b7ad6d68a`) · PyTorch Pass (`f5173a94e400`)<br>FP32 · 6.05e-05 / 6.05e-05 / 6.05e-05 · No restore in this path · `5979b7ec2c17` · [Run current configuration](training.en.md) · `ppo_with_custom_loss_fn` · step 1 `updated/encoder.encoder.net.mlp.2.weight`<br>FP64 · 3.57e-14 / 8.96e-09 / 9.81e-09 · No restore in this path · `99bed15643af` · [Run current configuration](training.en.md) · `ppo_with_custom_loss_fn`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `ppo_with_custom_loss_fn.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, three iterations · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2 passed, L3 mismatch<br>FP64 L2/L3 passed | Jittor Pass (`e697979c2ece`) · PyTorch Pass (`74847078c8ba`)<br>FP32 · 6.13e-05 / 6.13e-05 / 6.15e-05 · No restore in this path · `161df23dbdb2` · [Run current configuration](training.en.md) · `ppo_with_custom_loss_fn` · step 1 `updated/encoder.encoder.net.mlp.2.weight`<br>FP64 · 1.44e-13 / 8.5e-09 / 1.02e-08 · No restore in this path · `eac972297278` · [Run current configuration](training.en.md) · `ppo_with_custom_loss_fn`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/ppo_with_custom_loss_fn.py)

<a id="task-fa097118776f"></a>

## PPO learning-rate scheduling

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ppo_with_torch_lr_schedulers.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, three iterations · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`e8bdebd58831`) · PyTorch Pass (`2bc0cf6a70cd`)<br>FP32 · 1.19e-07 / 1.79e-07 / 9.54e-07 · No restore in this path · `e0ad36f95d77` · [Run current configuration](training.en.md) · `ppo_with_torch_lr_schedulers`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `ppo_with_torch_lr_schedulers.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, three iterations · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`57acea7cc200`) · PyTorch Pass (`ee2584956403`)<br>FP32 · 9.54e-07 / 2.38e-07 / 1.19e-07 · No restore in this path · `3346a205eb89` · [Run current configuration](training.en.md) · `ppo_with_torch_lr_schedulers`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/ppo_with_torch_lr_schedulers.py)

<a id="task-a0029bde30a8"></a>

## Separate value-function optimization

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `separate_vf_lr_and_optimizer.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, three iterations · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2 passed, L3 mismatch<br>FP64 L2/L3 passed | Jittor Pass (`d94482acf908`) · PyTorch Pass (`c12740e77d4c`)<br>FP32 · 2.25e-06 / 2.25e-06 / 2.25e-06 · No restore in this path · `7f1b68618a9d` · [Run current configuration](training.en.md) · `separate_vf_lr_and_optimizer` · step 1 `updated/encoder.actor_encoder.net.mlp.2.weight`<br>FP64 · 4.27e-15 / 1.53e-09 / 8.08e-10 · No restore in this path · `8c06d4ceb264` · [Run current configuration](training.en.md) · `separate_vf_lr_and_optimizer`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `separate_vf_lr_and_optimizer.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, three iterations · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2 passed, L3 mismatch<br>FP64 L2/L3 passed | Jittor Pass (`3ed1cff89069`) · PyTorch Pass (`d04dbd606e51`)<br>FP32 · 1.51e-06 / 1.53e-06 / 1.53e-06 · No restore in this path · `613b2354b690` · [Run current configuration](training.en.md) · `separate_vf_lr_and_optimizer` · step 1 `updated/encoder.actor_encoder.net.mlp.2.weight`<br>FP64 · 1.89e-15 / 1.66e-09 / 1.01e-10 · No restore in this path · `4ff9966e2678` · [Run current configuration](training.en.md) · `separate_vf_lr_and_optimizer`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/separate_vf_lr_and_optimizer.py)

<a id="task-5fa0b5516a54"></a>

## Autoregressive actions

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `autoregressive_actions.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`3ccccd0578e7`) · PyTorch Pass (`246e9c655f9b`)<br>FP32 · 1.43e-06 / 7.15e-07 / 4.77e-07 · No restore in this path · `afbe123b32bf` · [Run current configuration](training.en.md) · `autoregressive_actions`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `autoregressive_actions.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`cb1a8ba4d188`) · PyTorch Pass (`7a163e0d4e6a`)<br>FP32 · 4.77e-07 / 4.77e-07 / 2.38e-07 · No restore in this path · `5aa241131165` · [Run current configuration](training.en.md) · `autoregressive_actions`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/actions/autoregressive_actions.py)

<a id="task-6b9af67aefa6"></a>

## Custom action distributions

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_action_distribution.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`dbcb6b0d466e`) · PyTorch Pass (`e2cf0584c745`)<br>FP32 · 1.19e-07 / 9.54e-07 / 1.19e-07 · No restore in this path · `2174a903678b` · [Run current configuration](training.en.md) · `custom_action_distribution`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `custom_action_distribution.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`a861e0957550`) · PyTorch Pass (`e77113ad35ca`)<br>FP32 · 9.54e-07 / 5.96e-08 / 9.54e-07 · No restore in this path · `4d2c2fbfc811` · [Run current configuration](training.en.md) · `custom_action_distribution`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/actions/custom_action_distribution.py)

<a id="task-edd70a936078"></a>

## Nested action spaces

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `nested_action_spaces.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`edf93d71a488`) · PyTorch Pass (`36da85eb6776`)<br>FP32 · 9.54e-07 / 1.91e-06 / 3.81e-06 · No restore in this path · `2a3e55c78860` · [Run current configuration](training.en.md) · `nested_action_spaces`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `nested_action_spaces.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`f7ff9a5dbb96`) · PyTorch Pass (`b256c9174522`)<br>FP32 · 9.54e-07 / 1.91e-06 / 1.91e-06 · No restore in this path · `28767c03a145` · [Run current configuration](training.en.md) · `nested_action_spaces`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/actions/nested_action_spaces.py)

<a id="task-0aa74d037665"></a>

## Multi-agent cooperative training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `multi_agent_cartpole.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`4b6f0e99abea`) · PyTorch Pass (`cecc58d611d1`)<br>FP32 · 9.54e-07 / 2.09e-07 / 9.54e-07 · No restore in this path · `63d798356dab` · [Run current configuration](training.en.md) · `multi_agent_cartpole`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `multi_agent_cartpole.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`c9545e3fa836`) · PyTorch Pass (`6a79652c64a8`)<br>FP32 · 9.54e-07 / 5.96e-08 / 1.19e-07 · No restore in this path · `d0529d89840f` · [Run current configuration](training.en.md) · `multi_agent_cartpole`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/multi_agent_cartpole.py)

<a id="task-420019f9182d"></a>

## Heuristic and learned policies

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_heuristic_policy.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`09728e0bc551`) · PyTorch Pass (`111f71a77a21`)<br>FP32 · 9.54e-07 / 9.54e-07 / 9.54e-07 · No restore in this path · `cd3afe7d43f6` · [Run current configuration](training.en.md) · `custom_heuristic_policy`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `custom_heuristic_policy.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`74ee4c6ab1fc`) · PyTorch Pass (`8cb26b844762`)<br>FP32 · 9.54e-07 / 9.54e-07 / 9.54e-07 · No restore in this path · `586aa5696720` · [Run current configuration](training.en.md) · `custom_heuristic_policy`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/custom_heuristic_policy.py)

<a id="task-9779124ddd45"></a>

## PettingZoo independent learning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pettingzoo_independent_learning.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`195be0543628`) · PyTorch Pass (`c40b5ba652d4`)<br>FP32 · 9.54e-07 / 1.91e-06 / 4.77e-07 · No restore in this path · `a9a5b1dc29b5` · [Run current configuration](training.en.md) · `pettingzoo_independent_learning`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `pettingzoo_independent_learning.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`3de6073dc649`) · PyTorch Pass (`c5343ef4d866`)<br>FP32 · 4.77e-07 / 4.77e-07 / 9.54e-07 · No restore in this path · `7244d3766e3d` · [Run current configuration](training.en.md) · `pettingzoo_independent_learning`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/pettingzoo_independent_learning.py)

<a id="task-e81c19352e75"></a>

## PettingZoo parameter sharing

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pettingzoo_parameter_sharing.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`1214bad2dba1`) · PyTorch Pass (`d7c2c3e5e982`)<br>FP32 · 9.54e-07 / 9.54e-07 / 9.54e-07 · No restore in this path · `3724f5f7b34b` · [Run current configuration](training.en.md) · `pettingzoo_parameter_sharing`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `pettingzoo_parameter_sharing.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`38852d75fcbf`) · PyTorch Pass (`435d65460a07`)<br>FP32 · 4.77e-07 / 4.77e-07 / 9.54e-07 · No restore in this path · `c056d71eb966` · [Run current configuration](training.en.md) · `pettingzoo_parameter_sharing`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/pettingzoo_parameter_sharing.py)

<a id="task-14543913c55c"></a>

## OpenSpiel self-play

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `self_play_with_open_spiel.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, OpenSpiel random opponent, main policy updates only · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`85db9ee7341f`) · PyTorch Pass (`f974f4d2cb41`)<br>FP32 · 4.77e-07 / 2.38e-07 / 2.38e-07 · No restore in this path · `227e5e118aaa` · [Run current configuration](training.en.md) · `self_play_with_open_spiel`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `self_play_with_open_spiel.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, OpenSpiel random opponent, main policy updates only · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`b5fb26ce2c19`) · PyTorch Pass (`96b78c19b06b`)<br>FP32 · 2.38e-07 / 2.38e-07 / 2.38e-07 · No restore in this path · `5ccae76d71de` · [Run current configuration](training.en.md) · `self_play_with_open_spiel`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/self_play_with_open_spiel.py)

<a id="task-d192ed346c2f"></a>

## Centralized critic training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `centralized_critic.py`<br>L2/L3 · `92efde5b` · Centralized critic, two samples, clipped value loss at step 3 · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`3a3c4a9e61d8`) · PyTorch Pass (`1e2ed9c936d1`)<br>FP32 · 2.09e-07 / 2.53e-07 / 4.77e-07 · No restore in this path · `0528eb7cd108` · [Run current configuration](training.en.md) · `centralized_critic`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/centralized_critic.py)

<a id="task-54daa00d7612"></a>

## Replay buffers

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `replay_buffer_api.py` | L1 Fail | Jittor Fail (`a1cbd4c66b15`) · PyTorch Fail (`2b8ff67554b0`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/replay_buffer_api.py)

<a id="task-06f12d2691be"></a>

## Offline experience collection

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `cartpole_recording.py` | L1 Pass | Jittor Pass (`b11fcf67536d`) · PyTorch Pass (`878c97ef96e6`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/cartpole_recording.py)

<a id="task-295f8eecb4b0"></a>

## Custom offline training inputs

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_input_api.py` | L1 Fail | Jittor Fail (`0231eb7ceb02`) · PyTorch Fail (`19c9b78205f2`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/custom_input_api.py)

<a id="task-e4f17d8f4722"></a>

## Offline reinforcement learning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `offline_rl.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings<br>L2/L3 · `92efde5b` · CQL, 256 fixed transitions, twin Q and target updates · 1 worker · AMD EPYC 7763 64-Core Processor | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Pass<br>FP32 L2/L3 passed | Jittor Fail (`50d8a0d4e383`) · PyTorch Pass (`cdcc1de1781b`)<br>Jittor Pass (`26ff0666d347`) · PyTorch Pass (`c7b17f872064`)<br>Jittor Fail (`92a284633d5a`) · PyTorch Pass (`d49b5d1cbc01`)<br>Jittor Pass (`c4e0ae660f05`) · PyTorch Pass (`c9b2d09ad244`)<br>FP32 · 3.46e-06 / 2.38e-06 / 1.57e-05 · No restore in this path · `dda51c88b2e2` · [Run current configuration](training.en.md) · `offline_rl`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](rllib-config.en.md#activations) · `offline_rl.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/offline_rl.py)

<a id="task-70417023bb7c"></a>

## Behavior cloning and PPO fine-tuning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `train_w_bc_finetune_w_ppo.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`5683a577` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings<br>`c4d276d9` · Explicit ReLU in Torch model settings · return ≥ 200 before PPO, ≥ 250 after<br>L2/L3 · `92efde5b` · Three steps each of BC and PPO, batch size 64, restores 1 · 1 worker · AMD EPYC 7763 64-Core Processor | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Fail<br>5683a577 Explicit activation Fail<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Fail<br>c4d276d9 Explicit activation Pass<br>FP32 L2 incomplete, PPO initial weights differ, L3 mismatch<br>FP64 L2/L3 passed | Jittor Fail (`37dca87e5fc9`) · PyTorch Pass (`c18925375271`)<br>Jittor Fail (`d7da0048e9ba`) · PyTorch Pass (`83be78e5e02b`)<br>Jittor Fail (`605ad5c29149`) · PyTorch Pass (`20bb850f553f`)<br>Jittor Fail (`591414a35acb`) · PyTorch Pass (`c4452b000de6`)<br>Jittor Fail (`9790feeda35c`) · PyTorch Pass (`293b693aa17a`)<br>Jittor Pass (`6ca9903c3f5f`) · PyTorch Pass (`63835a0541d3`)<br>FP32 · 3.4e-06 / 3.4e-06 / 3.4e-06 · Model weights restored only · `68bda4d3b167` · [Run current configuration](training.en.md) · `train_w_bc_finetune_w_ppo` · step 1 `updated/bc/_pi.net.mlp.0.weight` · 7/12 PPO starting tensors differ<br>FP64 · 9.93e-15 / 9.93e-15 / 9.93e-15 · Weights restored via Ray’s FP32 conversion · `874eb26b2cdb` · [Run current configuration](training.en.md) · `train_w_bc_finetune_w_ppo` · 0/12 PPO starting tensors differ · max absolute restore error 2.87e-08<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](rllib-config.en.md#activations) · `train_w_bc_finetune_w_ppo.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/train_w_bc_finetune_w_ppo.py)

<a id="task-5c52a8fd6591"></a>

## Custom RL experiments

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_experiment.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, three iterations, restores 2 · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2 passed, L3 mismatch<br>FP64 L2/L3 passed | Jittor Pass (`0dd1dbd813c3`) · PyTorch Pass (`cc8421614763`)<br>FP32 · 4.65e-06 / 4.65e-06 / 7.23e-06 · Model weights restored only · `032880c26118` · [Run current configuration](training.en.md) · `custom_experiment` · step 1 `updated/encoder.actor_encoder.net.mlp.2.weight`<br>FP64 · 5.36e-15 / 4e-10 / 1.04e-14 · Weights restored via Ray’s FP32 conversion · `3ab4831b90cd` · [Run current configuration](training.en.md) · `custom_experiment` · max absolute restore error 2.94e-08<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_tune/custom_experiment.py)

<a id="task-725e79737c9c"></a>

## Custom RL logging

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_logger.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, fixed return and policy loss logging · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`ba74acb7d7e6`) · PyTorch Pass (`9409b77e3d75`)<br>FP32 · 2.35e-07 / 2.42e-07 / 2.46e-07 · No restore in this path · `ccc78af1537a` · [Run current configuration](training.en.md) · `custom_logger`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_tune/custom_logger.py)

<a id="task-7dca7e3403b5"></a>

## RL progress reporting

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_progress_reporter.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, three policy mappings and reporter columns · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`eace01877528`) · PyTorch Pass (`49569b6ccb25`)<br>FP32 · 9.54e-07 / 9.54e-07 / 9.54e-07 · No restore in this path · `8c353786f8ff` · [Run current configuration](training.en.md) · `custom_progress_reporter`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_tune/custom_progress_reporter.py)

<a id="task-eda48d072fe8"></a>

## Mixed-precision policy training and inference

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `float16_training_and_inference.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, three iterations · scale 1000 · atol 1e-3 · rtol 1e-2 · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP16 L2/L3 mismatch | Jittor Pass (`19976f140920`) · PyTorch Pass (`882d69b42bfa`)<br>FP16 · 0.0917 / 0.301 / 8.25 · No restore in this path · `7ce59b8823b2` · step 1 `scaled_grad/encoder.actor_encoder.net.mlp.0.bias` · entropy dtype mismatch<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/gpus/float16_training_and_inference.py)

<a id="task-f39d6dd959e6"></a>

## Learner GPU allocation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `fractional_gpus_per_learner.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, three iterations, 0.5 GPU assigned by Ray · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2 passed, L3 mismatch<br>FP64 L2/L3 passed | Jittor Pass (`7320bd2b1e19`) · PyTorch Pass (`74f817294ec4`)<br>FP32 · 2.07e-06 / 2.07e-06 / 2.07e-06 · No restore in this path · `e91bd16b5154` · [Run current configuration](training.en.md) · `fractional_gpus_per_learner` · step 1 `updated/encoder.actor_encoder.net.mlp.2.weight`<br>FP64 · 2.39e-15 / 1.44e-09 / 9.93e-10 · No restore in this path · `1f569d3cb50d` · [Run current configuration](training.en.md) · `fractional_gpus_per_learner`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/gpus/fractional_gpus_per_learner.py)

<a id="task-a9365ee95fe5"></a>

## Environment-runner GPU allocation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `gpus_on_env_runners.py` | L1 Pass | Jittor Pass (`c346732b3bc4`) · PyTorch Pass (`6cfecf722335`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/gpus/gpus_on_env_runners.py)

<a id="task-a6a410ef61ee"></a>

## Environment fault recovery

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `crashing_and_stalling_env.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, three iterations, one environment restart after a fault at step 3 · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`203d4fde8c43`) · PyTorch Pass (`ac423e4887c6`)<br>FP32 · 1.79e-07 / 9.54e-07 / 1.91e-06 · No restore in this path · `5aeeff7c32d4` · [Run current configuration](training.en.md) · `crashing_and_stalling_env`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `crashing_and_stalling_env.py`<br>L2/L3 · `92efde5b` · PPO · 64 env steps, three iterations, one environment restart after a fault at step 3 · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`d1bada511d09`) · PyTorch Pass (`46c340bbd434`)<br>FP32 · 9.54e-07 / 1.66e-07 / 9.54e-07 · No restore in this path · `21b86ccaa315` · [Run current configuration](training.en.md) · `crashing_and_stalling_env`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/fault_tolerance)

<a id="task-a6abf5696aeb"></a>

## NCCL AllReduce

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `nccl_allreduce_example.py` | L1 Pass† | Jittor Pass (`49f1d58cbe00`) · PyTorch Pass (`d8d9bd8dd787`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/util/collective/examples/nccl_allreduce_example.py)

<a id="task-391af94c8653"></a>

## NCCL point-to-point communication

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `nccl_p2p_example_multigpu.py` | L1 Pass† | Jittor Pass (`c1dd529bd3b2`) · PyTorch Pass (`6f41c9dde6fc`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](workflows.en.md) · `examples/run_workflow.py nccl`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/util/collective/examples/nccl_p2p_example_multigpu.py)

<a id="task-abee7eb5219c"></a>

## RL policy serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ray_serve_with_rllib.py` | L1 Pass | Jittor Pass (`d56f9d217f85`) · PyTorch Pass (`80c83a06dee8`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](workflows.en.md) · `examples/run_workflow.py policy`


[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_serve)

<a id="task-0788cd878e68"></a>

## Distributed graph neural network training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `distributed_sage_example.py` | L1 Fail | Jittor Fail (`ec20bd2bb0da`) · PyTorch Pass (`1263610c8de9`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch_geometric)

<a id="task-25fb327ada9e"></a>

## Transformer population-based training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pbt_transformers.py` | L1 Fail | Jittor Fail (`6a0dc4d2ddf1`) · PyTorch Fail (`114324a718c1`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pbt_transformers)

<a id="task-0b1cb409cce7"></a>

## DCGAN population-based training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pbt_dcgan_mnist_func.py` | L1 Fail | Jittor Fail (`fef9dcec28bb`) · PyTorch Fail (`fda18bddbbc6`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pbt_dcgan_mnist)

<a id="task-ebf3b19687c6"></a>

## Lightning model tuning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `mnist_ptl_mini.py`<br>`92efde5b` · Lightning Tune, synthetic grayscale images (128 train, 64 test), 1 trial, 1 epoch<br>`5683a577` · Lightning Tune, synthetic grayscale images (128 train, 64 test), 1 trial, 1 epoch<br>`2f78cfaa` · Lightning Tune, synthetic grayscale images (128 train, 64 test), 1 trial, 1 epoch<br>`c4d276d9` · Lightning Tune, synthetic grayscale images (128 train, 64 test), 1 trial, 1 epoch · layer_1=32, layer_2=64, lr=0.001, batch_size=32<br>L2/L3 · `c4d276d9` · Lightning 1.9.5, synthetic MNIST, batch 32 · 1 worker · x86_64 | Baseline L1 Fail<br>Pinned 92efde5b Synthetic data Fail<br>5683a577 Synthetic data Fail<br>2f78cfaa Synthetic data Fail<br>c4d276d9 Synthetic data Pass<br>FP32 L2 passed, L3 mismatch<br>FP64 L2/L3 passed | Jittor Fail (`86eb2f82675d`) · PyTorch Pass (`96e32324146b`)<br>Jittor Fail (`f3c14b375a1a`) · PyTorch Pass (`9da3087162eb`)<br>Jittor Fail (`b45a5caf4219`) · PyTorch Pass (`c1456ee243d4`)<br>Jittor Fail (`2375acac0c4b`) · PyTorch Pass (`ceff4123446e`)<br>Jittor Pass (`8bc8bff732ea`) · PyTorch Pass (`dab6d87bb364`)<br>FP32 · 5.31e-06 / 5.31e-06 / 5.31e-06 · No restore in this path · `9bd5036b2709` · [Run current configuration](training.en.md) · `mnist_ptl_mini` · step 1 `updated/layer_1.weight`<br>FP64 · 9.37e-16 / 2.55e-15 / 4.25e-15 · No restore in this path · `a73e92a077ac` · [Run current configuration](training.en.md) · `mnist_ptl_mini`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](workflows.en.md) · `examples/run_workflow.py lightning`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/mnist_ptl_mini.py)

<a id="task-5a5bd1da60d1"></a>

## LightGBM tuning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `lightgbm_example.py` | L1 Pass† | Jittor Pass (`90499d7f6580`) · PyTorch Pass (`b1cd94b33026`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/lightgbm_example.py)

<a id="task-08406c58aaee"></a>

## XGBoost tuning and resource adaptation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `xgboost_example.py` | L1 Pass† | Jittor Pass (`af15dc6e13c5`) · PyTorch Pass (`ddd3a9af4933`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/xgboost_example.py)

<a id="task-d16885483234"></a>

## Distributed TensorFlow training basics

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tensorflow_quick_start.py` | L1 Pass† | Jittor Pass (`3caa44cfb91f`) · PyTorch Pass (`29460bd27e98`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tensorflow_quick_start.py)

<a id="task-aff3e150c344"></a>

## TensorFlow image classification

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tensorflow_mnist_example.py` | L1 Pass† | Jittor Pass (`d2fe04837445`) · PyTorch Pass (`44b065c8ac2d`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tensorflow_mnist_example.py)

<a id="task-e855eede94fb"></a>

## TensorFlow autoencoder training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tensorflow_autoencoder_example.py` | L1 Fail | Jittor Fail (`209de6f32745`) · PyTorch Fail (`354417d2ab05`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tensorflow_autoencoder_example.py)

<a id="task-ac5e8a48e2f1"></a>

## Distributed TensorFlow tuning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tune_tensorflow_mnist_example.py` | L1 Pass† | Jittor Pass (`5e934ceffdd9`) · PyTorch Pass (`fb9f8a399214`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tune_tensorflow_mnist_example.py)

<a id="task-0b0d4bb11e1e"></a>

## TensorFlow and Keras tuning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tf_mnist_example.py` | L1 Pass† | Jittor Pass (`5a9764cd073a`) · PyTorch Pass (`278696e82067`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/tf_mnist_example.py)

<a id="task-d610dc6e5fd9"></a>

## Horovod distributed training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `horovod_pytorch_example.py` | L1 Blocked | Jittor Blocked (`d625c4f2f2e2`) · PyTorch Pass (`30de8b73c304`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `horovod_pytorch_example.py` | L1 Blocked | Jittor Blocked (`4053bf8277ae`) · PyTorch Pass (`1c2197c8d97e`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/horovod/horovod_pytorch_example.py)

<a id="task-0cb51454076f"></a>

## Horovod tuning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `horovod_tune_example.py` | L1 Blocked | Jittor Blocked (`7b0f845af413`) · PyTorch Pass (`18ab51768761`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `horovod_tune_example.py` | L1 Blocked | Jittor Blocked (`2219171d629b`) · PyTorch Pass (`98061e429cd0`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/horovod/horovod_tune_example.py)

<a id="task-2b14d825d5f6"></a>

## AWS Neuron serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/aws_neuron_core_inference_serve.py)

<a id="task-fcdaa89d8dc3"></a>

## Custom VPG algorithm

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `vpg_custom_algorithm.py`<br>L2/L3 · `92efde5b` · VPG · 10 episodes · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`780ffcaa668f`) · PyTorch Pass (`42472a55d7c6`)<br>FP32 · 1.79e-07 / 9.54e-07 / 1.19e-07 · No restore in this path · `16f650e92786` · [Run current configuration](training.en.md) · `vpg_custom_algorithm`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `vpg_custom_algorithm.py`<br>L2/L3 · `92efde5b` · VPG · 10 episodes · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`1fdd65b66e7f`) · PyTorch Pass (`fa567c0bcea6`)<br>FP32 · 1.64e-07 / 1.19e-07 / 9.54e-07 · No restore in this path · `ceaa6f12e6d5` · [Run current configuration](training.en.md) · `vpg_custom_algorithm`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/algorithms/vpg_custom_algorithm.py)

<a id="task-11db2d00e3ef"></a>

## APPO with shared-data actors

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `appo_custom_algorithm_w_shared_data_actor.py`<br>L2/L3 · `92efde5b` · APPO, 63 rewards per update via a shared actor · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`1b09f3a056db`) · PyTorch Pass (`8b79a7b8ac6d`)<br>FP32 · 1.43e-06 / 0.000183 / 7.63e-06 · No restore in this path · `be33ab08ca01` · [Run current configuration](training.en.md) · `appo_custom_algorithm_w_shared_data_actor`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `appo_custom_algorithm_w_shared_data_actor.py`<br>L2/L3 · `92efde5b` · APPO, 63 rewards per update via a shared actor · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`d4ecb2069095`) · PyTorch Pass (`3df0fcacb0ef`)<br>FP32 · 1.91e-06 / 0.000153 / 0.000122 · No restore in this path · `8b61b67e2c32` · [Run current configuration](training.en.md) · `appo_custom_algorithm_w_shared_data_actor`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](workflows.en.md) · `examples/run_workflow.py appo`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/algorithms/appo_custom_algorithm_w_shared_data_actor.py)

<a id="task-22234902830e"></a>

## MAML meta-learning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `maml_lr_supervised_learning.py`<br>L2/L3 · `92efde5b` · MAML, five inner and five outer samples · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`41806a237590`) · PyTorch Pass (`e743bea27480`)<br>FP32 · 2.38e-07 / 1.79e-07 / 3.58e-07 · No restore in this path · `55cde0c90385` · [Run current configuration](training.en.md) · `maml_lr_supervised_learning`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/algorithms/maml_lr_supervised_learning.py)

<a id="task-c1fe3a9af7b0"></a>

## Count-based curiosity

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `count_based_curiosity.py`<br>L2/L3 · `92efde5b` · PPO · 256 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`a8baba249618`) · PyTorch Pass (`9895043cef83`)<br>FP32 · 2.38e-07 / 2.38e-07 / 1.19e-07 · No restore in this path · `4e8a3ba0add6` · [Run current configuration](training.en.md) · `count_based_curiosity`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `count_based_curiosity.py`<br>L2/L3 · `92efde5b` · PPO · 256 env steps · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`cac6fe75caa4`) · PyTorch Pass (`311be93dcbbf`)<br>FP32 · 1.19e-07 / 2.38e-07 / 1.19e-07 · No restore in this path · `242bca2c0f5f` · [Run current configuration](training.en.md) · `count_based_curiosity`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curiosity/count_based_curiosity.py)

<a id="task-4f2c75d6ee0d"></a>

## Distance-based curiosity

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `euclidian_distance_based_curiosity.py`<br>L2/L3 · `92efde5b` · PPO · 256 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 (original batch) L2/L3 passed<br>FP32 (seeded reset) L2 passed, L3 mismatch<br>FP64 (seeded reset) L2/L3 passed | Jittor Pass (`79016280d121`) · PyTorch Pass (`9da37ba03246`)<br>FP32 (original batch) · 7.41e-07 / 9.54e-07 / 9.54e-07 · No restore in this path · `c8c5c6491fcb` · [Run current configuration](training.en.md) · `euclidian_distance_based_curiosity`<br>FP32 (seeded reset) · 3.74e-06 / 3.74e-06 / 3.74e-06 · No restore in this path · `a00914be24b2` · [Run current configuration](training.en.md) · `euclidian_distance_based_curiosity` · step 1 `updated/encoder.actor_encoder.net.mlp.2.weight`<br>FP64 (seeded reset) · 1.78e-15 / 1.78e-15 / 7.9e-10 · No restore in this path · `beb10afa9ab7` · [Run current configuration](training.en.md) · `euclidian_distance_based_curiosity`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `euclidian_distance_based_curiosity.py`<br>L2/L3 · `92efde5b` · PPO · 256 env steps · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 (original batch) L2/L3 passed<br>FP32 (seeded reset) L2/L3 passed<br>FP64 (seeded reset) L2/L3 passed | Jittor Pass (`04619e210763`) · PyTorch Pass (`b7e4a0d44676`)<br>FP32 (original batch) · 9.54e-07 / 9.54e-07 / 9.54e-07 · No restore in this path · `70bda08fbe2c` · [Run current configuration](training.en.md) · `euclidian_distance_based_curiosity`<br>FP32 (seeded reset) · 1.1e-06 / 1.11e-06 / 1.11e-06 · No restore in this path · `da5c269e3ad3` · [Run current configuration](training.en.md) · `euclidian_distance_based_curiosity`<br>FP64 (seeded reset) · 1.78e-15 / 1.64e-15 / 7.9e-10 · No restore in this path · `e1c6c7b5e742` · [Run current configuration](training.en.md) · `euclidian_distance_based_curiosity`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curiosity/euclidian_distance_based_curiosity.py)

<a id="task-c511febc74e3"></a>

## Intrinsic curiosity model exploration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `intrinsic_curiosity_model_based_curiosity.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings<br>L2/L3 · `92efde5b` · PPO · 64 env steps, policy and curiosity modules · 1 worker · AMD EPYC 7763 64-Core Processor | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Pass<br>FP32 L2/L3 passed | Jittor Fail (`5e8d17b56cab`) · PyTorch Pass (`d977e20b9508`)<br>Jittor Pass (`1a3782379360`) · PyTorch Pass (`79886460c1cd`)<br>Jittor Fail (`ee00129237e5`) · PyTorch Pass (`427a0b379911`)<br>Jittor Pass (`fde59ddbcd15`) · PyTorch Pass (`70d1c519fa4d`)<br>FP32 · 7.93e-07 / 7.97e-07 / 7.99e-07 · No restore in this path · `f0330223d905` · [Run current configuration](training.en.md) · `intrinsic_curiosity_model_based_curiosity`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `intrinsic_curiosity_model_based_curiosity.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings<br>L2/L3 · `92efde5b` · PPO · 64 env steps, policy and curiosity modules · 1 worker · NVIDIA GeForce RTX 4090 | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Pass<br>FP32 L2/L3 passed | Jittor Fail (`3b6c3d464fdd`) · PyTorch Pass (`7508aa723cb5`)<br>Jittor Pass (`7af7461b776d`) · PyTorch Pass (`d704b1beffa3`)<br>Jittor Fail (`169352b29111`) · PyTorch Pass (`f1ff69d3999a`)<br>Jittor Pass (`8805ba03fe86`) · PyTorch Pass (`f54e2314f753`)<br>FP32 · 5.18e-07 / 5.18e-07 / 5.18e-07 · No restore in this path · `7a8cc7e404e5` · [Run current configuration](training.en.md) · `intrinsic_curiosity_model_based_curiosity`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](rllib-config.en.md#activations) · `intrinsic_curiosity_model_based_curiosity.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curiosity/intrinsic_curiosity_model_based_curiosity.py)

<a id="task-af87df8a3b3c"></a>

## Curriculum learning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `curriculum_learning.py`<br>L2/L3 · `92efde5b` · PPO · 256 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`2c138f668930`) · PyTorch Pass (`bf0c596fc730`)<br>FP32 · 3.87e-07 / 4.02e-07 / 4.1e-07 · No restore in this path · `e0a038d3e079` · [Run current configuration](training.en.md) · `curriculum_learning`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `curriculum_learning.py`<br>L2/L3 · `92efde5b` · PPO · 256 env steps · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed | Jittor Pass (`9d51cf433a92`) · PyTorch Pass (`15f52c6f87e7`)<br>FP32 · 2.27e-07 / 2.35e-07 / 2.38e-07 · No restore in this path · `7b3bb14647ba` · [Run current configuration](training.en.md) · `curriculum_learning`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curriculum)

<a id="task-ac7093851605"></a>

## Hierarchical reinforcement learning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `hierarchical_training.py`<br>L2/L3 · `92efde5b` · PPO · 512 env steps · 1 worker · AMD EPYC 7763 64-Core Processor | L1 Pass<br>FP32 L2 passed, L3 mismatch<br>FP64 L2/L3 passed | Jittor Pass (`63b55a0736f8`) · PyTorch Pass (`ebf8133d75e4`)<br>FP32 · 3.28e-06 / 3.3e-06 / 3.31e-06 · No restore in this path · `269e676538cb` · [Run current configuration](training.en.md) · `hierarchical_training` · step 1 `updated/high_level_policy/pi.net.mlp.0.weight`<br>FP64 · 2.35e-15 / 2.41e-15 / 2.47e-15 · No restore in this path · `9d3031086581` · [Run current configuration](training.en.md) · `hierarchical_training`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| CUDA | L1 · `e05f8d44` · `hierarchical_training.py`<br>L2/L3 · `92efde5b` · PPO · 512 env steps · 1 worker · NVIDIA GeForce RTX 4090 | L1 Pass<br>FP32 L2/L3 passed<br>FP64 L2/L3 passed | Jittor Pass (`f123ca98ad7c`) · PyTorch Pass (`9ea4cf0afefe`)<br>FP32 · 9.54e-07 / 9.54e-07 / 9.54e-07 · No restore in this path · `c5c2d1468eb8` · [Run current configuration](training.en.md) · `hierarchical_training`<br>FP64 · 3.72e-15 / 3.92e-15 / 3.99e-15 · No restore in this path · `137997492695` · [Run current configuration](training.en.md) · `hierarchical_training`<br>[Three-step max abs. errors](testing.en.md#training-comparisons) | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/hierarchical)

<a id="task-35fac7b314d6"></a>

## Drone waypoint control

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `quadx_waypoints.py` | L1 Fail | Jittor Fail (`2c4cc372f4b9`) · PyTorch Fail (`ce04efff26f5`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `quadx_waypoints.py` | L1 Fail | Jittor Fail (`8550818b866e`) · PyTorch Fail (`e866ea8b09f7`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/quadx_waypoints.py)

<a id="task-041e3f380891"></a>

## Training data prefetch and transfer benchmark

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `auto_pipeline_for_host_to_device_data_transfer.py` | L1 Fail | Jittor Fail (`04947abc88c2`) · PyTorch Fail (`bae7a9a6db13`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/torch_data_prefetch_benchmark)

<a id="task-e4904488ed7d"></a>

## Intel Gaudi serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/intel_gaudi_inference_serve.py)

<a id="task-dda5fdd54e44"></a>

## Scikit-learn model serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `sklearn_quickstart.py` | L1 Pass† | Jittor Pass (`0fcd073f79b3`) · PyTorch Pass (`279b87785c00`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](upstream-guide.en.md#arguments) · `tools/example_command.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/sklearn_quickstart.py)

<a id="task-1caf5e4bc21f"></a>

## TensorFlow model serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tutorial_tensorflow.py` | L1 Pass† | Jittor Pass (`65e2a75f61c5`) · PyTorch Pass (`3836935f2097`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](workflows.en.md) · `examples/run_workflow.py tensorflow`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/tutorial_tensorflow.py)

<a id="task-08f0e69257b4"></a>

## Legacy parametric actions

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `parametric_actions_cartpole.py` | L1 Fail | Jittor Fail (`b214b788a59b`) · PyTorch Fail (`743b5a14d621`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/parametric_actions_cartpole.py)

<a id="task-60584041fd3f"></a>

## Legacy attention policy training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `attention_net_supervised.py` | L1 Fail | Jittor Fail (`1ee0d096dac9`) · PyTorch Fail (`2da82ee6fd1b`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/attention_net_supervised.py)

<a id="task-590d78ddfdd2"></a>

## Legacy connector policy inference

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `run_connector_policy.py` | L1 Pass | Jittor Pass (`939ab6cbd1f1`) · PyTorch Pass (`05344cf3a2c6`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Run](rllib-config.en.md#legacy) · `run_connector_policy.py`


[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/connectors/run_connector_policy.py)

<a id="task-67ccdaa5cdd5"></a>

## Legacy checkpoint self-play

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `self_play_with_policy_checkpoint.py` | L1 Fail | Jittor Fail (`86fea2e4eaee`) · PyTorch Fail (`a29f30e2118f`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/connectors/self_play_with_policy_checkpoint.py)

<a id="offline-training"></a>

## Local training comparison

[examples/offline_training.py](../examples/offline_training.py)

| Device | Selected configuration | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | float32, batch=4, width=2, 3 steps | Partially verified | L3; max abs error=0; atol=1e-06, rtol=1e-05 | Distributed execution and other sizes/dtypes |

CPU retest · `f722430a` · Slurm 300983 · L3 · n=60 · max abs error=0 · atol=1e-06, rtol=1e-05

<a id="execution-results"></a>

## Execution evidence

- jittor CPU: 11/11 official nodes passed; upstream 2.48.0; framework 2.0.0; AMD EPYC 7763 64-Core Processor; SHA256 `4d81fa515c2c06c86e0fa01dc57ece19bc8a7c913cbcc72f6bc83543317bac8c`.
- torch CPU: 11/11 official nodes passed; upstream 2.48.0; framework 2.11.0+cu128; AMD EPYC 7763 64-Core Processor; SHA256 `c508e4dad1cc86a2654ae6d9aa17b710a1b77d14a16535755a6501c35c856eea`.
