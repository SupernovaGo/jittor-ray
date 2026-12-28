# Validation records

[中文](validation.md) · [English](validation.en.md)

**Jittor L1 · 111/142 tasks passed across revisions** (14 additional tasks from retests). Excluding external framework checks, the count is 100/131. Each retest requires both backends to pass the same configuration on all selected devices at one revision. This includes offline inference and explicit model settings.

Ordered by recommended implementation priority; complete the tasks above first.

[Support](support.en.md) · [Acceptance criteria](testing.en.md#acceptance-criteria)

The historical L1 baseline uses `e05f8d44`, whose source tree matches upstream [`307663f9`](https://github.com/Jittor/jittor/commit/307663f936ac0fbaad7082e2b486276901fd4a87). A historical result alone does not verify the pinned build `92efde5b`. † External framework, environment check only.

Retest on `92efde5b` · 14/18 tasks passed with both backends using the same configuration on all selected devices. Includes explicit settings and offline inference. The historical L1 totals are unchanged.

Retest on `5683a577` · 1/5 tasks passed with both backends using the same configuration on all selected devices. The historical L1 totals are unchanged.

Retest on `90c501d0` · 4/4 tasks passed with both backends using the same configuration on all selected devices. The historical L1 totals are unchanged.

Retest on `2f78cfaa` · 9/18 tasks passed with both backends using the same configuration on all selected devices. Includes explicit settings and offline inference. The historical L1 totals are unchanged.

<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 11 selected official nodes | Pinned Partially verified 11/11<br>f722430a retest 11/11 | jittor: 11/11 passed; torch: 11/11 passed | Remaining official tests and distributed workers |
| CUDA | 17 single-GPU and 6 dual-GPU nodes | Pinned Blocked 20/23<br>f722430a retest 20/23 | Pinned Jittor · 20 passed, 1 failed, 2 skipped | Other configurations |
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

NVIDIA GeForce RTX 4090 (2 GPUs) · Driver 580.178.04 · Slurm 312910.1 (Jittor), 313010 (PyTorch)

NVIDIA GeForce RTX 4090 (2 GPUs) · Driver 580.178.04 · Slurm 263590

The pinned Jittor run and the retest failed the automatic transfer timing assertion. Each check validated device, dtype, shape and values for 30/30 outputs (10 manual, 10 with automatic transfer off, 10 on). Performance remains open.

[Node outcomes and report hashes](../support/results.json)

<a id="task-5bd94c415348"></a>

## Distributed PyTorch training basics

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `torch_quick_start.py`<br>`92efde5b` · torchvision `42603011` · local FashionMNIST<br>`2f78cfaa` · Representative<br>`2f78cfaa` · torchvision `42603011` · local FashionMNIST | Baseline L1 Fail<br>Pinned 92efde5b Pinned torchvision Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Pinned torchvision Pass | Jittor Fail (`258702`) · PyTorch Pass (`258702`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Fail · PyTorch Pass · Slurm `304831`<br>Jittor Pass · PyTorch Pass · Slurm `304922` | Other configurations |
| CUDA | L1 · `e05f8d44` · `torch_quick_start.py`<br>`92efde5b` · torchvision `42603011` · local FashionMNIST<br>`2f78cfaa` · Representative<br>`2f78cfaa` · torchvision `42603011` · local FashionMNIST | Baseline L1 Fail<br>Pinned 92efde5b Pinned torchvision Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Pinned torchvision Pass | Jittor Fail (`258703`) · PyTorch Pass (`258703`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Fail · PyTorch Pass · Slurm `304830`<br>Jittor Pass · PyTorch Pass · Slurm `304963` | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/torch_quick_start.py)

<a id="task-2c4f93f7e272"></a>

## Distributed image classification training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `torch_fashion_mnist_example.py`<br>`92efde5b` · torchvision `42603011` · local FashionMNIST<br>`2f78cfaa` · Representative<br>`2f78cfaa` · torchvision `42603011` · local FashionMNIST | Baseline L1 Fail<br>Pinned 92efde5b Pinned torchvision Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Pinned torchvision Pass | Jittor Fail (`258702`) · PyTorch Pass (`258702`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Fail · PyTorch Pass · Slurm `304831`<br>Jittor Pass · PyTorch Pass · Slurm `304922` | Other configurations |
| CUDA | L1 · `e05f8d44` · `torch_fashion_mnist_example.py`<br>`92efde5b` · torchvision `42603011` · local FashionMNIST<br>`2f78cfaa` · Representative<br>`2f78cfaa` · torchvision `42603011` · local FashionMNIST | Baseline L1 Fail<br>Pinned 92efde5b Pinned torchvision Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Pinned torchvision Pass | Jittor Fail (`258703`) · PyTorch Pass (`258703`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Fail · PyTorch Pass · Slurm `304830`<br>Jittor Pass · PyTorch Pass · Slurm `304963` | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/torch_fashion_mnist_example.py)

<a id="task-54012e160ae1"></a>

## Hyperparameter tuning basics

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | `--smoke-test`, 10 trials, 5 reports each<br>L1 · `e05f8d44` · `tune_basic_example.py` | Pinned Partially verified<br>L1 Pass | L1 · jittor best `mean_loss=-7.08734297` · torch best `mean_loss=-7.08734297` · Slurm `312910`<br>Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Model training and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/tune_basic_example.py)

<a id="task-b5fdc532326a"></a>

## PyTorch model tuning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `mnist_pytorch.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `mnist_pytorch.py` | L1 Pass | Jittor Pass (`258703`) · PyTorch Pass (`258703`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/mnist_pytorch.py)

<a id="task-16f5a30fa9ea"></a>

## Distributed training with Tune

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tune_torch_regression_example.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `tune_torch_regression_example.py` | L1 Pass | Jittor Pass (`258703`) · PyTorch Pass (`258703`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/tune_torch_regression_example.py)

<a id="task-985bb70c8b7a"></a>

## Distributed Transformers training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `transformers_torch_trainer_basic.py`<br>`92efde5b` · Tiny BERT, synthetic text, two workers, three steps and a checkpoint<br>`2f78cfaa` · Tiny BERT, synthetic text, two workers, three steps and a checkpoint | Baseline L1 Fail<br>Pinned 92efde5b Tiny BERT Pass<br>2f78cfaa Tiny BERT Pass | Jittor Fail (`258702`) · PyTorch Pass (`258702`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Pass · PyTorch Pass · Slurm `304831` | Other configurations |
| CUDA | L1 · `e05f8d44` · `transformers_torch_trainer_basic.py`<br>`92efde5b` · Tiny BERT, synthetic text, two workers, three steps and a checkpoint<br>`2f78cfaa` · Tiny BERT, synthetic text, two workers, three steps and a checkpoint | Baseline L1 Fail<br>Pinned 92efde5b Tiny BERT Pass<br>2f78cfaa Tiny BERT Pass | Jittor Fail (`258703`) · PyTorch Pass (`258703`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Pass · PyTorch Pass · Slurm `304830` | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/transformers)

<a id="task-2270a286ec5e"></a>

## Ray Data datasets and batch processing

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 4 CPUs, 1 Tune trial over `ray.data.range(10)`<br>L1 · `e05f8d44` · `key_concepts.py` | Pinned Partially verified<br>L1 Pass | L1 · both environments read each row 0–9 exactly once · Slurm `312910`<br>Jittor Pass (`259692`) · PyTorch Pass (`259692`) | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/doc_code/key_concepts.py)

<a id="task-58152f42e8bf"></a>

## Data preprocessing and feature transforms

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | Official split, scaling, imputation, custom transform and concatenation examples<br>L1 · `e05f8d44` · `preprocessors.py` | Pinned Partially verified<br>L1 Pass | L1 · 9/9 checks in both environments · Slurm `312910`<br>Jittor Pass (`258702`) · PyTorch Pass (`258702`) | XGBoost trainer section and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/doc_code/preprocessors.py)

<a id="task-3e8d19ef599a"></a>

## Serve deployment basics

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `quickstart.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/quickstart.py)

<a id="task-77297bf16356"></a>

## Transformers generation and translation serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `translator_example.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `translator_example.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/transformers_example.py)

<a id="task-d2161a2572e1"></a>

## Whisper speech-recognition serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `whisper_example.py` | L1 Pass† | Jittor Pass (`258704`) · PyTorch Pass (`261506`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/whisper_example.py)

<a id="task-2c61083cfd99"></a>

## Dynamic request batching

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `batching_guide.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/batching_guide.py)

<a id="task-acf30101121c"></a>

## Streaming generation serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `streaming_tutorial.py`<br>`92efde5b` · Tiny GPT-2, offline random weights, HTTP 200 and streamed response chunks, no quality check<br>`90c501d0` · Tiny GPT-2, offline random weights, HTTP 200 and streamed response chunks, no quality check<br>`2f78cfaa` · Tiny GPT-2, offline random weights, HTTP 200 and streamed response chunks, no quality check | Baseline L1 Pass<br>Pinned 92efde5b Tiny GPT-2 Pass<br>90c501d0 Tiny GPT-2 Pass<br>2f78cfaa Tiny GPT-2 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Pass · PyTorch Pass · Slurm `305258`<br>Jittor Pass · PyTorch Pass · Slurm `304831` | Other configurations |
| CUDA | L1 · `e05f8d44` · `streaming_tutorial.py`<br>`92efde5b` · Tiny GPT-2, offline random weights, HTTP 200 and streamed response chunks, no quality check<br>`90c501d0` · Tiny GPT-2, offline random weights, HTTP 200 and streamed response chunks, no quality check<br>`2f78cfaa` · Tiny GPT-2, offline random weights, HTTP 200 and streamed response chunks, no quality check | Baseline L1 Fail<br>Pinned 92efde5b Tiny GPT-2 Pass<br>90c501d0 Tiny GPT-2 Pass<br>2f78cfaa Tiny GPT-2 Fail | Jittor Fail (`258704`) · PyTorch Pass (`258704`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Pass · PyTorch Pass · Slurm `305295`<br>Jittor Fail · PyTorch Pass · Slurm `304830` | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/streaming_tutorial.py)

<a id="task-642d2e4e64d1"></a>

## Batch image classification

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `huggingface_vit_batch_prediction.ipynb` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `huggingface_vit_batch_prediction.ipynb` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/examples/pytorch_resnet_batch_prediction.ipynb)

<a id="task-714564f3dc09"></a>

## Batch object detection

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `batch_inference_object_detection.ipynb`<br>`92efde5b` · 4 synthetic images, random weights, resize 64, Jittor vision ops<br>`2f78cfaa` · 4 synthetic images, random weights, resize 64, Jittor vision ops | Baseline L1 Fail<br>Pinned 92efde5b Offline detection Pass<br>2f78cfaa Offline detection Pass | Jittor Fail (`258702`) · PyTorch Pass (`258702`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Pass · PyTorch Pass · Slurm `304831` | Other configurations |
| CUDA | L1 · `e05f8d44` · `batch_inference_object_detection.ipynb`<br>`92efde5b` · 4 synthetic images, random weights, resize 64, Jittor vision ops<br>`2f78cfaa` · 4 synthetic images, random weights, resize 64, Jittor vision ops | Baseline L1 Fail<br>Pinned 92efde5b Offline detection Pass<br>2f78cfaa Offline detection Pass | Jittor Fail (`258704`) · PyTorch Pass (`258704`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Pass · PyTorch Pass · Slurm `304830` | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/examples/batch_inference_object_detection.ipynb)

<a id="task-4f3a0203cd00"></a>

## vLLM text-generation serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `vllm_example.py` | L1 Blocked | Jittor Blocked (`258704`) · PyTorch Blocked (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/vllm_example.py)

<a id="task-1a331d320704"></a>

## Text-classification serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `distilbert.py`<br>`92efde5b` · Tiny DistilBERT, offline random weights, HTTP 200 and class label and score range, no quality check<br>`90c501d0` · Tiny DistilBERT, offline random weights, HTTP 200 and class label and score range, no quality check<br>`2f78cfaa` · Tiny DistilBERT, offline random weights, HTTP 200 and class label and score range, no quality check | Baseline L1 Pass<br>Pinned 92efde5b Tiny DistilBERT Pass<br>90c501d0 Tiny DistilBERT Pass<br>2f78cfaa Tiny DistilBERT Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Pass · PyTorch Pass · Slurm `305258`<br>Jittor Pass · PyTorch Pass · Slurm `304831` | Other configurations |
| CUDA | L1 · `e05f8d44` · `distilbert.py`<br>`92efde5b` · Tiny DistilBERT, offline random weights, HTTP 200 and class label and score range, no quality check<br>`90c501d0` · Tiny DistilBERT, offline random weights, HTTP 200 and class label and score range, no quality check<br>`2f78cfaa` · Tiny DistilBERT, offline random weights, HTTP 200 and class label and score range, no quality check | Baseline L1 Fail<br>Pinned 92efde5b Tiny DistilBERT Pass<br>90c501d0 Tiny DistilBERT Pass<br>2f78cfaa Tiny DistilBERT Fail | Jittor Fail (`258704`) · PyTorch Pass (`258704`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Pass · PyTorch Pass · Slurm `305295`<br>Jittor Fail · PyTorch Pass · Slurm `304830` | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/distilbert.py)

<a id="task-7c84f7a7ade7"></a>

## Image-classification serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `image_classifier_example.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `image_classifier_example.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/resnet50_example.py)

<a id="task-c3f21dcec1dc"></a>

## Object-detection serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `object_detection.py` | L1 Blocked | Jittor Blocked (`258704`) · PyTorch Blocked (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/object_detection.py)

<a id="task-528fbb7f4a8e"></a>

## Image-generation serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `stable_diffusion.py` | L1 Fail | Jittor Fail (`258704`) · PyTorch Fail (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/stable_diffusion.py)

<a id="task-9429675c2dfc"></a>

## Post-training policy inference

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `policy_inference_after_training.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/inference)

<a id="task-bd790ba3eef1"></a>

## ASHA tuning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `async_hyperband_example.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/async_hyperband_example.py)

<a id="task-8702accccfb5"></a>

## HyperBand scheduling

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `hyperband_example.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/hyperband_example.py)

<a id="task-db13fda39a04"></a>

## Optuna search

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `optuna_example.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/optuna_example.py)

<a id="task-3e9de432c113"></a>

## HyperOpt conditional search

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `hyperopt_conditional_search_space_example.py` | L1 Pass | Jittor Pass (`260942`) · PyTorch Pass (`260942`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/hyperopt_conditional_search_space_example.py)

<a id="task-67d76eed050d"></a>

## Bayesian optimization

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `bayesopt_example.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/bayesopt_example.py)

<a id="task-a924e3d86df8"></a>

## Ax search

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ax_example.py`<br>`92efde5b` · Ax search, 10 trials<br>`5683a577` · Ax search, 10 trials<br>`2f78cfaa` · Ax search, 10 trials | Baseline L1 Fail<br>Pinned 92efde5b Ax search Fail<br>5683a577 Ax search Fail<br>2f78cfaa Ax search Fail | Jittor Fail (`261706`) · PyTorch Pass (`261706`)<br>Jittor Fail · PyTorch Pass · Slurm `312910`<br>Jittor Fail · PyTorch Pass · Slurm `306576`<br>Jittor Fail · PyTorch Pass · Slurm `304831` | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/ax_example.py)

<a id="task-5371a6d2b070"></a>

## BOHB tuning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `bohb_example.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/bohb_example.py)

<a id="task-f26aa943f24e"></a>

## Nevergrad search

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `nevergrad_example.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/nevergrad_example.py)

<a id="task-bd186b5f45aa"></a>

## Population-based training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pbt_example.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pbt_example.py)

<a id="task-c3050f68e51a"></a>

## Population-based bandits

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pb2_example.py` | L1 Pass | Jittor Pass (`261506`) · PyTorch Pass (`261506`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pb2_example.py)

<a id="task-7f855888ee85"></a>

## Tuning checkpoints

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_func_checkpointing.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/custom_func_checkpointing.py)

<a id="task-b9d6056900f8"></a>

## Tuning logging

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `logging_example.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/logging_example.py)

<a id="task-c23358f76fd4"></a>

## MLflow experiment tracking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `mlflow_example.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/mlflow_example.py)

<a id="task-119542a936e6"></a>

## Distributed training with Accelerate

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `accelerate_torch_trainer.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `accelerate_torch_trainer.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/accelerate)

<a id="task-745ebfae204a"></a>

## Distributed training with DeepSpeed

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `deepspeed_torch_trainer.py` | L1 Blocked | Jittor Blocked (`259195`) · PyTorch Pass (`261594`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/deepspeed)

<a id="task-56691f8ee810"></a>

## Custom data sources

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_datasource_example.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/doc_code/custom_datasource_example.py)

<a id="task-26df02d9899c"></a>

## WandB experiment tracking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `lightning_exp_tracking_wandb.py` | L1 Blocked | Jittor Blocked (`258702`) · PyTorch Blocked (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/lightning_exp_tracking_wandb.py)

<a id="task-f3a70e69fddc"></a>

## TensorBoard training monitoring

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `lightning_exp_tracking_tensorboard.py`<br>`92efde5b` · Lightning TensorBoard, two CPU workers, 5 epochs<br>`5683a577` · Lightning TensorBoard, two CPU workers, 5 epochs<br>`2f78cfaa` · Lightning TensorBoard, two CPU workers, 5 epochs | Baseline L1 Fail<br>Pinned 92efde5b Two-worker training Pass<br>5683a577 Two-worker training Pass<br>2f78cfaa Two-worker training Fail | Jittor Fail (`261061`) · PyTorch Pass (`261061`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Pass · PyTorch Pass · Slurm `306576`<br>Jittor Fail · PyTorch Pass · Slurm `304831` | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/lightning_exp_tracking_tensorboard.py)

<a id="task-7266365922c5"></a>

## Comet experiment tracking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `lightning_exp_tracking_comet.py` | L1 Blocked | Jittor Blocked (`258702`) · PyTorch Blocked (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/lightning_exp_tracking_comet.py)

<a id="task-bf570eb990e9"></a>

## Custom distributed trainers

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_trainer.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/air/examples/custom_trainer.py)

<a id="task-a28e0448ef29"></a>

## Multiplexed model serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `multiplexed.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/multiplexed.py)

<a id="task-8a8448f3fa48"></a>

## FastAPI service integration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `fastapi_example.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/fastapi_example.py)

<a id="task-3e4462c37adc"></a>

## Gradio interactive serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `gradio-integration.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/gradio-integration.py)

<a id="task-69edc79509b5"></a>

## HTTP request and connection handling

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `http_guide.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/http_guide/http_guide.py)

<a id="task-c27e5c6053b5"></a>

## HTTP response streaming

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `streaming_example.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/http_guide/streaming_example.py)

<a id="task-20da4925ba18"></a>

## WebSocket serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `websockets_example.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/http_guide/websockets_example.py)

<a id="task-1e30dd945e2e"></a>

## gRPC serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `grpc_guide.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/grpc_proxy)

<a id="task-f780e03546c2"></a>

## Composed model services

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `chaining_example.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/model_composition)

<a id="task-29463e4de389"></a>

## Parameterized serving applications

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `app_builder.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/app_builder.py)

<a id="task-0fa7526b929d"></a>

## Deployment configuration and updates

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `model_deployment.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/configure_serve_deployment)

<a id="task-c9287a09ecca"></a>

## Model-serving autoscaling

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `autoscale_model_comp_example.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/autoscale_model_comp_example.py)

<a id="task-bf046db62fa8"></a>

## Custom request routing

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_request_router_app.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/custom_request_router_app.py)

<a id="task-ad0d28d40395"></a>

## Serving load shedding

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `load_shedding.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/load_shedding.py)

<a id="task-a3e46eb209aa"></a>

## Request concurrency and timeout management

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `requests_best_practices.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/requests_best_practices.py)

<a id="task-17d61160702f"></a>

## Service fault recovery

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `sleepy_pid.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/fault_tolerance)

<a id="task-a4305125dd32"></a>

## Serving logs and metrics

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_metric_snippet.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/monitoring)

<a id="task-174bff2acf45"></a>

## Deployment dependency isolation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `varying_deps.py` | L1 Pass | Jittor Pass (`260942`) · PyTorch Pass (`260942`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/varying_deps.py)

<a id="task-039bbc9f919e"></a>

## Production text-classification deployment

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `text_ml.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `text_ml.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/production_guide/text_ml.py)

<a id="task-26ecfe79692e"></a>

## Remote tuning with Ray Client

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `run_tune.py` | L1 Fail | Jittor Fail (`260942`) · PyTorch Fail (`260942`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/util/client/examples/run_tune.py)

<a id="task-5d51496fd1c1"></a>

## RL training metrics

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_metrics_in_algorithm_training_step.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `custom_metrics_in_algorithm_training_step.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/metrics)

<a id="task-afc1fb2bfc9b"></a>

## Policy checkpoint saving and restoration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `checkpoint_by_custom_criteria.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/checkpoints/continue_training_from_checkpoint.py)

<a id="task-a180813c0424"></a>

## Policy model export

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `onnx_torch_lstm.py` | L1 Fail | Jittor Fail (`258702`) · PyTorch Fail (`261506`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/checkpoints/cartpole_dqn_export.py)

<a id="task-6e3704a828fc"></a>

## Custom Gym environments

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_gym_env.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `custom_gym_env.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/custom_gym_env.py)

<a id="task-7929d77180bd"></a>

## Environment rendering and recording

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `env_rendering_and_recording.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `env_rendering_and_recording.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/env_rendering_and_recording.py)

<a id="task-620d973022ef"></a>

## Asynchronous environment vectorization

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `async_gym_env_vectorization.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `async_gym_env_vectorization.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/async_gym_env_vectorization.py)

<a id="task-7a6b4ae8d0c5"></a>

## Multi-agent environment action scheduling

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `agents_act_in_sequence.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `agents_act_in_sequence.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/agents_act_in_sequence.py)

<a id="task-5cbd1b407e2d"></a>

## Protobuf observation spaces

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `env_w_protobuf_observations.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `env_w_protobuf_observations.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/env_w_protobuf_observations.py)

<a id="task-1e596e93c0cb"></a>

## External environment TCP integration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `env_connecting_to_rllib_w_tcp_client.py` | L1 Incomplete | Jittor Incomplete (`258702`) · PyTorch Incomplete (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `env_connecting_to_rllib_w_tcp_client.py` | L1 Incomplete | Jittor Incomplete (`258704`) · PyTorch Incomplete (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/env_connecting_to_rllib_w_tcp_client.py)

<a id="task-7716848d945d"></a>

## Unity3D simulation integration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `unity3d_env_local.py` | L1 Blocked | Jittor Blocked (`258702`) · PyTorch Blocked (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/unity3d_env_local.py)

<a id="task-3c3e5ca4c072"></a>

## Bandit recommendation environment

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `bandit_envs_recommender_system.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/classes/multi_agent/bandit_envs_recommender_system.py)

<a id="task-d873f1bc23de"></a>

## Custom policy networks

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_lstm_rl_module.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `custom_lstm_rl_module.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/custom_cnn_rl_module.py)

<a id="task-1a8692e0bc24"></a>

## Policy action masking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `action_masking_rl_module.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Pass | Jittor Fail (`258702`) · PyTorch Pass (`258702`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Fail · PyTorch Pass · Slurm `304831`<br>Jittor Pass · PyTorch Pass · Slurm `304845` | Other configurations |
| CUDA | L1 · `e05f8d44` · `action_masking_rl_module.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Pass | Jittor Fail (`258704`) · PyTorch Pass (`258704`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Fail · PyTorch Pass · Slurm `304830`<br>Jittor Pass · PyTorch Pass · Slurm `304963` | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/action_masking_rl_module.py)

<a id="task-42257cdb709f"></a>

## Policy module API migration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `migrate_modelv2_to_new_api_stack_by_config.py`<br>`92efde5b` · Policy migration, return threshold 350<br>`5683a577` · Policy migration, return threshold 350<br>`2f78cfaa` · Policy migration, return threshold 350 | Baseline L1 Fail<br>Pinned 92efde5b Policy migration Fail<br>5683a577 Policy migration Fail<br>2f78cfaa Policy migration Fail | Jittor Fail (`258702`) · PyTorch Pass (`258702`)<br>Jittor Fail · PyTorch Pass · Slurm `312910`<br>Jittor Fail · PyTorch Pass · Slurm `306733`<br>Jittor Fail · PyTorch Pass · Slurm `304831` | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/migrate_modelv2_to_new_api_stack_by_config.py)

<a id="task-abbfad5799f4"></a>

## Policy pretraining and multi-agent transfer

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pretraining_single_agent_training_multi_agent.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/pretraining_single_agent_training_multi_agent.py)

<a id="task-4acc5348affb"></a>

## Custom observation preprocessing

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `single_agent_observation_preprocessor.py`<br>`92efde5b` · Representative<br>`90c501d0` · Representative<br>`2f78cfaa` · Representative | Baseline L1 Fail<br>Pinned 92efde5b Representative Pass<br>90c501d0 Representative Pass<br>2f78cfaa Representative Fail | Jittor Fail (`258702`) · PyTorch Pass (`258702`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Pass · PyTorch Pass · Slurm `305258`<br>Jittor Fail · PyTorch Pass · Slurm `304831` | Other configurations |
| CUDA | L1 · `e05f8d44` · `single_agent_observation_preprocessor.py`<br>`92efde5b` · Representative<br>`90c501d0` · Representative<br>`2f78cfaa` · Representative | Baseline L1 Fail<br>Pinned 92efde5b Representative Pass<br>90c501d0 Representative Pass<br>2f78cfaa Representative Fail | Jittor Fail (`258704`) · PyTorch Pass (`258704`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Pass · PyTorch Pass · Slurm `305295`<br>Jittor Fail · PyTorch Pass · Slurm `304830` | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/single_agent_observation_preprocessor.py)

<a id="task-ac76fdc4b5cb"></a>

## Dictionary observation flattening

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `flatten_observations_dict_space.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `flatten_observations_dict_space.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/flatten_observations_dict_space.py)

<a id="task-dc308a3b7848"></a>

## Observation frame stacking

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `frame_stacking.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Pass | Jittor Fail (`258702`) · PyTorch Pass (`258702`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Fail · PyTorch Pass · Slurm `304831`<br>Jittor Pass · PyTorch Pass · Slurm `304845` | Other configurations |
| CUDA | L1 · `e05f8d44` · `frame_stacking.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Pass | Jittor Fail (`258704`) · PyTorch Pass (`258704`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Fail · PyTorch Pass · Slurm `304830`<br>Jittor Pass · PyTorch Pass · Slurm `304963` | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/frame_stacking.py)

<a id="task-3841760fff69"></a>

## Observation normalization

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `mean_std_filtering.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Pass | Jittor Fail (`258702`) · PyTorch Pass (`258702`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Fail · PyTorch Pass · Slurm `304831`<br>Jittor Pass · PyTorch Pass · Slurm `304845` | Other configurations |
| CUDA | L1 · `e05f8d44` · `mean_std_filtering.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Pass | Jittor Fail (`258704`) · PyTorch Pass (`258704`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Fail · PyTorch Pass · Slurm `304830`<br>Jittor Pass · PyTorch Pass · Slurm `304963` | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/mean_std_filtering.py)

<a id="task-b736c79bfa12"></a>

## Previous actions and rewards

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `prev_actions_prev_rewards.py`<br>`92efde5b` · Representative<br>`90c501d0` · Representative<br>`2f78cfaa` · Representative | Baseline L1 Fail<br>Pinned 92efde5b Representative Pass<br>90c501d0 Representative Pass<br>2f78cfaa Representative Fail | Jittor Fail (`258702`) · PyTorch Pass (`258702`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Pass · PyTorch Pass · Slurm `305258`<br>Jittor Fail · PyTorch Pass · Slurm `304831` | Other configurations |
| CUDA | L1 · `e05f8d44` · `prev_actions_prev_rewards.py`<br>`92efde5b` · Representative<br>`90c501d0` · Representative<br>`2f78cfaa` · Representative | Baseline L1 Fail<br>Pinned 92efde5b Representative Pass<br>90c501d0 Representative Pass<br>2f78cfaa Representative Fail | Jittor Fail (`258704`) · PyTorch Pass (`258704`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Pass · PyTorch Pass · Slurm `305295`<br>Jittor Fail · PyTorch Pass · Slurm `304830` | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/prev_actions_prev_rewards.py)

<a id="task-b103b2b57d27"></a>

## Custom policy evaluation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_evaluation.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `custom_evaluation.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/evaluation/custom_evaluation.py)

<a id="task-7ea2466117c4"></a>

## Evaluation parallel to training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `evaluation_parallel_to_training.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `evaluation_parallel_to_training.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/evaluation/evaluation_parallel_to_training.py)

<a id="task-626eb7bffacd"></a>

## Deterministic sampling and debugging

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `deterministic_sampling_and_training.py` | L1 Fail | Jittor Fail (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `deterministic_sampling_and_training.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/debugging)

<a id="task-2ee1b30e6bfd"></a>

## PPO module loading

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ppo_load_rl_modules.py` | L1 Fail | Jittor Fail (`258702`) · PyTorch Fail (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/ppo_load_rl_modules.py)

<a id="task-fc40a931c29b"></a>

## Custom PPO loss

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ppo_with_custom_loss_fn.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `ppo_with_custom_loss_fn.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/ppo_with_custom_loss_fn.py)

<a id="task-fa097118776f"></a>

## PPO learning-rate scheduling

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ppo_with_torch_lr_schedulers.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `ppo_with_torch_lr_schedulers.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/ppo_with_torch_lr_schedulers.py)

<a id="task-a0029bde30a8"></a>

## Separate value-function optimization

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `separate_vf_lr_and_optimizer.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `separate_vf_lr_and_optimizer.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/separate_vf_lr_and_optimizer.py)

<a id="task-5fa0b5516a54"></a>

## Autoregressive actions

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `autoregressive_actions.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `autoregressive_actions.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/actions/autoregressive_actions.py)

<a id="task-6b9af67aefa6"></a>

## Custom action distributions

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_action_distribution.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `custom_action_distribution.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/actions/custom_action_distribution.py)

<a id="task-edd70a936078"></a>

## Nested action spaces

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `nested_action_spaces.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `nested_action_spaces.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/actions/nested_action_spaces.py)

<a id="task-0aa74d037665"></a>

## Multi-agent cooperative training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `multi_agent_cartpole.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `multi_agent_cartpole.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/multi_agent_cartpole.py)

<a id="task-420019f9182d"></a>

## Heuristic and learned policies

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_heuristic_policy.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `custom_heuristic_policy.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/custom_heuristic_policy.py)

<a id="task-9779124ddd45"></a>

## PettingZoo independent learning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pettingzoo_independent_learning.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `pettingzoo_independent_learning.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/pettingzoo_independent_learning.py)

<a id="task-e81c19352e75"></a>

## PettingZoo parameter sharing

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pettingzoo_parameter_sharing.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `pettingzoo_parameter_sharing.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/pettingzoo_parameter_sharing.py)

<a id="task-14543913c55c"></a>

## OpenSpiel self-play

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `self_play_with_open_spiel.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `self_play_with_open_spiel.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/self_play_with_open_spiel.py)

<a id="task-d192ed346c2f"></a>

## Centralized critic training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `centralized_critic.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/centralized_critic.py)

<a id="task-54daa00d7612"></a>

## Replay buffers

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `replay_buffer_api.py` | L1 Fail | Jittor Fail (`258702`) · PyTorch Fail (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/replay_buffer_api.py)

<a id="task-06f12d2691be"></a>

## Offline experience collection

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `cartpole_recording.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/cartpole_recording.py)

<a id="task-295f8eecb4b0"></a>

## Custom offline training inputs

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_input_api.py` | L1 Fail | Jittor Fail (`258702`) · PyTorch Fail (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/custom_input_api.py)

<a id="task-e4f17d8f4722"></a>

## Offline reinforcement learning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `offline_rl.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Pass | Jittor Fail (`258702`) · PyTorch Pass (`258702`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Fail · PyTorch Pass · Slurm `304831`<br>Jittor Pass · PyTorch Pass · Slurm `304845` | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/offline_rl.py)

<a id="task-70417023bb7c"></a>

## Behavior cloning and PPO fine-tuning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `train_w_bc_finetune_w_ppo.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`5683a577` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Fail<br>5683a577 Explicit activation Fail<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Fail | Jittor Fail (`258702`) · PyTorch Pass (`258702`)<br>Jittor Fail · PyTorch Pass · Slurm `312910`<br>Jittor Fail · PyTorch Pass · Slurm `306733`<br>Jittor Fail · PyTorch Pass · Slurm `304831`<br>Jittor Fail · PyTorch Pass · Slurm `305135` | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/train_w_bc_finetune_w_ppo.py)

<a id="task-5c52a8fd6591"></a>

## Custom RL experiments

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_experiment.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_tune/custom_experiment.py)

<a id="task-725e79737c9c"></a>

## Custom RL logging

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_logger.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_tune/custom_logger.py)

<a id="task-7dca7e3403b5"></a>

## RL progress reporting

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_progress_reporter.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_tune/custom_progress_reporter.py)

<a id="task-eda48d072fe8"></a>

## Mixed-precision policy training and inference

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `float16_training_and_inference.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/gpus/float16_training_and_inference.py)

<a id="task-f39d6dd959e6"></a>

## Learner GPU allocation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `fractional_gpus_per_learner.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/gpus/fractional_gpus_per_learner.py)

<a id="task-a9365ee95fe5"></a>

## Environment-runner GPU allocation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `gpus_on_env_runners.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/gpus/gpus_on_env_runners.py)

<a id="task-a6a410ef61ee"></a>

## Environment fault recovery

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `crashing_and_stalling_env.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `crashing_and_stalling_env.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/fault_tolerance)

<a id="task-a6abf5696aeb"></a>

## NCCL AllReduce

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `nccl_allreduce_example.py` | L1 Pass† | Jittor Pass (`259417`) · PyTorch Pass (`259417`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/util/collective/examples/nccl_allreduce_example.py)

<a id="task-391af94c8653"></a>

## NCCL point-to-point communication

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `nccl_p2p_example_multigpu.py` | L1 Pass† | Jittor Pass (`259417`) · PyTorch Pass (`259417`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/util/collective/examples/nccl_p2p_example_multigpu.py)

<a id="task-abee7eb5219c"></a>

## RL policy serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ray_serve_with_rllib.py` | L1 Pass | Jittor Pass (`260942`) · PyTorch Pass (`260942`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_serve)

<a id="task-0788cd878e68"></a>

## Distributed graph neural network training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `distributed_sage_example.py` | L1 Fail | Jittor Fail (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch_geometric)

<a id="task-25fb327ada9e"></a>

## Transformer population-based training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pbt_transformers.py` | L1 Fail | Jittor Fail (`258702`) · PyTorch Fail (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pbt_transformers)

<a id="task-0b1cb409cce7"></a>

## DCGAN population-based training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pbt_dcgan_mnist_func.py` | L1 Fail | Jittor Fail (`258702`) · PyTorch Fail (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pbt_dcgan_mnist)

<a id="task-ebf3b19687c6"></a>

## Lightning model tuning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `mnist_ptl_mini.py`<br>`92efde5b` · Lightning Tune, synthetic grayscale images (128 train, 64 test), 1 trial, 1 epoch<br>`5683a577` · Lightning Tune, synthetic grayscale images (128 train, 64 test), 1 trial, 1 epoch<br>`2f78cfaa` · Lightning Tune, synthetic grayscale images (128 train, 64 test), 1 trial, 1 epoch | Baseline L1 Fail<br>Pinned 92efde5b Synthetic data Fail<br>5683a577 Synthetic data Fail<br>2f78cfaa Synthetic data Fail | Jittor Fail (`260942`) · PyTorch Pass (`260942`)<br>Jittor Fail · PyTorch Pass · Slurm `312910`<br>Jittor Fail · PyTorch Pass · Slurm `306576`<br>Jittor Fail · PyTorch Pass · Slurm `304831` | Other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/mnist_ptl_mini.py)

<a id="task-5a5bd1da60d1"></a>

## LightGBM tuning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `lightgbm_example.py` | L1 Pass† | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/lightgbm_example.py)

<a id="task-08406c58aaee"></a>

## XGBoost tuning and resource adaptation

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `xgboost_example.py` | L1 Pass† | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/xgboost_example.py)

<a id="task-d16885483234"></a>

## Distributed TensorFlow training basics

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tensorflow_quick_start.py` | L1 Pass† | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tensorflow_quick_start.py)

<a id="task-aff3e150c344"></a>

## TensorFlow image classification

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tensorflow_mnist_example.py` | L1 Pass† | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tensorflow_mnist_example.py)

<a id="task-e855eede94fb"></a>

## TensorFlow autoencoder training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tensorflow_autoencoder_example.py` | L1 Fail | Jittor Fail (`258702`) · PyTorch Fail (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tensorflow_autoencoder_example.py)

<a id="task-ac5e8a48e2f1"></a>

## Distributed TensorFlow tuning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tune_tensorflow_mnist_example.py` | L1 Pass† | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tune_tensorflow_mnist_example.py)

<a id="task-0b0d4bb11e1e"></a>

## TensorFlow and Keras tuning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tf_mnist_example.py` | L1 Pass† | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/tf_mnist_example.py)

<a id="task-d610dc6e5fd9"></a>

## Horovod distributed training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `horovod_pytorch_example.py` | L1 Blocked | Jittor Blocked (`258702`) · PyTorch Pass (`263161`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `horovod_pytorch_example.py` | L1 Blocked | Jittor Blocked (`258703`) · PyTorch Pass (`263161`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/horovod/horovod_pytorch_example.py)

<a id="task-0cb51454076f"></a>

## Horovod tuning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `horovod_tune_example.py` | L1 Blocked | Jittor Blocked (`258702`) · PyTorch Pass (`263161`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `horovod_tune_example.py` | L1 Blocked | Jittor Blocked (`258703`) · PyTorch Pass (`263161`) | Pinned build and other configurations |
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
| CPU | L1 · `e05f8d44` · `vpg_custom_algorithm.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `vpg_custom_algorithm.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/algorithms/vpg_custom_algorithm.py)

<a id="task-11db2d00e3ef"></a>

## APPO with shared-data actors

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `appo_custom_algorithm_w_shared_data_actor.py` | L1 Pass | Jittor Pass (`261061`) · PyTorch Pass (`261061`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `appo_custom_algorithm_w_shared_data_actor.py` | L1 Pass | Jittor Pass (`261061`) · PyTorch Pass (`261061`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/algorithms/appo_custom_algorithm_w_shared_data_actor.py)

<a id="task-22234902830e"></a>

## MAML meta-learning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `maml_lr_supervised_learning.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/algorithms/maml_lr_supervised_learning.py)

<a id="task-c1fe3a9af7b0"></a>

## Count-based curiosity

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `count_based_curiosity.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `count_based_curiosity.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curiosity/count_based_curiosity.py)

<a id="task-4f2c75d6ee0d"></a>

## Distance-based curiosity

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `euclidian_distance_based_curiosity.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `euclidian_distance_based_curiosity.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curiosity/euclidian_distance_based_curiosity.py)

<a id="task-c511febc74e3"></a>

## Intrinsic curiosity model exploration

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `intrinsic_curiosity_model_based_curiosity.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Pass | Jittor Fail (`258702`) · PyTorch Pass (`258702`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Fail · PyTorch Pass · Slurm `304831`<br>Jittor Pass · PyTorch Pass · Slurm `304845` | Other configurations |
| CUDA | L1 · `e05f8d44` · `intrinsic_curiosity_model_based_curiosity.py`<br>`92efde5b` · Explicit ReLU in Torch model settings<br>`2f78cfaa` · Representative<br>`2f78cfaa` · Explicit ReLU in Torch model settings | Baseline L1 Fail<br>Pinned 92efde5b Explicit activation Pass<br>2f78cfaa Representative Fail<br>2f78cfaa Explicit activation Pass | Jittor Fail (`258704`) · PyTorch Pass (`258704`)<br>Jittor Pass · PyTorch Pass · Slurm `312910`<br>Jittor Fail · PyTorch Pass · Slurm `304830`<br>Jittor Pass · PyTorch Pass · Slurm `304963` | Other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curiosity/intrinsic_curiosity_model_based_curiosity.py)

<a id="task-af87df8a3b3c"></a>

## Curriculum learning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `curriculum_learning.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `curriculum_learning.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curriculum)

<a id="task-ac7093851605"></a>

## Hierarchical reinforcement learning

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `hierarchical_training.py` | L1 Pass | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `hierarchical_training.py` | L1 Pass | Jittor Pass (`258704`) · PyTorch Pass (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/hierarchical)

<a id="task-35fac7b314d6"></a>

## Drone waypoint control

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `quadx_waypoints.py` | L1 Fail | Jittor Fail (`258702`) · PyTorch Fail (`258702`) | Pinned build and other configurations |
| CUDA | L1 · `e05f8d44` · `quadx_waypoints.py` | L1 Fail | Jittor Fail (`258704`) · PyTorch Fail (`258704`) | Pinned build and other configurations |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/quadx_waypoints.py)

<a id="task-041e3f380891"></a>

## Training data prefetch and transfer benchmark

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | — | Unverified | — | Other configurations |
| CUDA | L1 · `e05f8d44` · `auto_pipeline_for_host_to_device_data_transfer.py` | L1 Fail | Jittor Fail (`258704`) · PyTorch Fail (`258704`) | Pinned build and other configurations |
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
| CPU | L1 · `e05f8d44` · `sklearn_quickstart.py` | L1 Pass† | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/sklearn_quickstart.py)

<a id="task-1caf5e4bc21f"></a>

## TensorFlow model serving

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tutorial_tensorflow.py` | L1 Pass† | Jittor Pass (`258702`) · PyTorch Pass (`258702`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/tutorial_tensorflow.py)

<a id="task-08f0e69257b4"></a>

## Legacy parametric actions

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `parametric_actions_cartpole.py` | L1 Fail | Jittor Fail (`263159`) · PyTorch Fail (`263159`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/parametric_actions_cartpole.py)

<a id="task-60584041fd3f"></a>

## Legacy attention policy training

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `attention_net_supervised.py` | L1 Fail | Jittor Fail (`261506`) · PyTorch Fail (`261506`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/attention_net_supervised.py)

<a id="task-590d78ddfdd2"></a>

## Legacy connector policy inference

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `run_connector_policy.py` | L1 Pass | Jittor Pass (`261506`) · PyTorch Pass (`261506`) | Pinned build and other configurations |
| CUDA | — | Unverified | — | Hardware execution pending |
| ROCm | — | Unverified | — | Hardware execution pending |
| Ascend | — | Unverified | — | Hardware execution pending |

[Official example](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/connectors/run_connector_policy.py)

<a id="task-67ccdaa5cdd5"></a>

## Legacy checkpoint self-play

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `self_play_with_policy_checkpoint.py` | L1 Fail | Jittor Fail (`261506`) · PyTorch Fail (`261506`) | Pinned build and other configurations |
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
