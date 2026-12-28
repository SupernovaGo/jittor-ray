# 验证记录

[中文](validation.md) · [English](validation.en.md)

**Jittor L1 跨版本累计通过 111/142 项**，其中复测新增 14 项。扣除外部框架环境检查后为 100/131。复测要求在同一版本、同一配置下，两个框架均通过全部所选设备。包含离线推理和显式模型配置。

按建议实施优先级排序，优先完成上方任务。

[功能支持](support.md) · [验收标准](testing.md#acceptance-criteria)

L1 历史基线来自实测提交 `e05f8d44`，源码与上游 [`307663f9`](https://github.com/Jittor/jittor/commit/307663f936ac0fbaad7082e2b486276901fd4a87) 一致。仅列历史结果时，仓库锁定版 `92efde5b` 在该设备上仍未验证。† 使用外部框架，仅验证环境。

`92efde5b` 复测 · 14/18 项在同一配置下，两端均通过全部所选设备。含显式配置和离线推理。单独统计，不改变 L1 基线总数。

`5683a577` 复测 · 1/5 项在同一配置下，两端均通过全部所选设备。单独统计，不改变 L1 基线总数。

`90c501d0` 复测 · 4/4 项在同一配置下，两端均通过全部所选设备。单独统计，不改变 L1 基线总数。

`2f78cfaa` 复测 · 9/18 项在同一配置下，两端均通过全部所选设备。含显式配置和离线推理。单独统计，不改变 L1 基线总数。

<a id="unit-tests"></a>

## 单测

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 11 个官方节点 | 锁定版部分验证 11/11<br>f722430a 复测 11/11 | jittor: 11/11 通过; torch: 11/11 通过 | 其余官方测试及分布式 worker |
| CUDA | 单卡 17 项、双卡 6 项 | 锁定版阻塞 20/23<br>f722430a 复测 20/23 | 锁定版 Jittor · 20 通过，1 失败，2 跳过 | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

CPU 选定节点：`python/ray/air/tests/test_torch_tensor_utils.py::test_move_tensors_to_device`, `python/ray/air/tests/test_torch_tensor_utils.py::test_move_invalid_batch_type`, `python/ray/train/tests/test_torch_checkpoint.py::test_from_state_dict`, `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_invalid_args`, `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_single_tensor`, `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_single_tensor_dtype`, `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_single_tensor_columns`, `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_multi_input`, `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_multi_input_single_dtype`, `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_multi_input_multi_dtype`, `python/ray/train/tests/test_torch_utils.py::test_contains_tensor`

<a id="unit-retest"></a>

### 上游版本复测

Jittor [`f722430a`](https://github.com/Jittor/jittor/commit/f722430ac61e86be148e21aa013614264e88b157) · PyTorch `2.11.0+cu128` · Slurm `300983`

AMD EPYC 7763 64-Core Processor · 2 × NVIDIA GeForce RTX 4090 · driver 580.178.04

各列依次为通过、失败、跳过的数量。复测不改变锁定版状态。

| 设备 | Jittor | PyTorch |
|---|---:|---:|
| CPU | 11 / 0 / 0 | 11 / 0 / 0 |
| CUDA × 1 | 14 / 1 / 2 | 15 / 0 / 2 |
| CUDA × 2 | 6 / 0 / 0 | 6 / 0 / 0 |

`python/ray/train/tests/test_gpu_auto_transfer.py::test_auto_transfer_data_from_host_to_device[cuda-True]` · `assert 0.15033599734306335 >= 27.97020721435547`

自动搬运耗时断言失败，独立检查的 30 个输出均正确。两端跳过相同的两项 Arrow 测试，节点见下方。

### CUDA

支持状态以锁定版为准。复测使用同一组选定节点。

| 环境 | 版本 | 结果 | 作业 |
|---|---|---|---|
| 锁定版 Jittor | `92efde5bfc62848c13f9512ad85567c223f8bb7d` | 20 通过，1 失败，2 跳过 | 312910 |
| 原生 PyTorch | `2.11.0+cu128` | 21 通过，0 失败，2 跳过 | 313010 |
| 旧锁定版 Jittor | `0a23c2410cf3571e15200466b4caf4019f90d8cf` | 14 通过，7 失败，2 跳过 | 232406, 232447 |
| Jittor 复测 | `747ac151baf7bb123c3bfea418c70473f6f62b81` | 20 通过，1 失败，2 跳过 | 263590 |
| 原 PyTorch 记录 | `2.11.0+cu128` | 20 通过，1 失败，2 跳过 | 263590 |

**失败项**

- 锁定版 Jittor · `python/ray/train/tests/test_gpu_auto_transfer.py::test_auto_transfer_data_from_host_to_device[cuda-True]` · `assert 0.11961600184440613 >= 27.204639434814453`
- 旧锁定版 Jittor · `python/ray/train/tests/test_gpu_auto_transfer.py::test_auto_transfer_data_from_host_to_device[cuda-True]` · `assert 0.3169998526573181 >= 27.446444146335125`
- 旧锁定版 Jittor · `python/ray/train/tests/test_gpu.py::test_torch_prepare_model` · `TypeError: cannot pickle 'TorchNamespace' object`
- 旧锁定版 Jittor · `python/ray/train/tests/test_gpu.py::test_torch_prepare_model_uses_device` · `TypeError: cannot pickle 'TorchNamespace' object`
- 旧锁定版 Jittor · `python/ray/train/tests/test_gpu.py::test_torch_prepare_dataloader[LinearDataset]` · `ray.train.base_trainer.TrainingFailedError: The Ray Train run failed.`
- 旧锁定版 Jittor · `python/ray/train/tests/test_gpu.py::test_torch_prepare_dataloader[LinearDatasetDict]` · `ray.train.base_trainer.TrainingFailedError: The Ray Train run failed.`
- 旧锁定版 Jittor · `python/ray/train/tests/test_gpu.py::test_torch_prepare_dataloader[NonTensorDataset]` · `ray.train.base_trainer.TrainingFailedError: The Ray Train run failed.`
- 旧锁定版 Jittor · `python/ray/train/tests/test_gpu.py::test_torch_fail_on_nccl_timeout` · `TypeError: cannot pickle 'TorchNamespace' object`
- Jittor 复测 · `python/ray/train/tests/test_gpu_auto_transfer.py::test_auto_transfer_data_from_host_to_device[cuda-True]` · `assert 0.3330239951610565 >= 29.812480926513672`
- 原 PyTorch 记录 · `python/ray/train/tests/test_gpu.py::test_torch_fail_on_nccl_timeout` · `Failed: Timeout >180.0s`

**跳过项**

- `python/ray/train/tests/test_iter_torch_batches_gpu.py::test_custom_batch_collate_fn[True-cuda:0-default-arrow]` · `Collate function not found for (arrow, default)`
- `python/ray/train/tests/test_iter_torch_batches_gpu.py::test_custom_batch_collate_fn[False-cuda:0-default-arrow]` · `Collate function not found for (arrow, default)`

NVIDIA GeForce RTX 4090 (2 GPUs) · Driver 580.178.04 · Slurm 312910.1 (Jittor), 313010 (PyTorch)

NVIDIA GeForce RTX 4090 (2 GPUs) · Driver 580.178.04 · Slurm 263590

Jittor 锁定版与复测版均未通过自动搬运的耗时断言。各自的独立检查中，手动搬运、关闭自动搬运、开启自动搬运各 10 次，30/30 个输出的设备、类型、形状和数值均符合预期。性能优化待处理。

[逐项结果和报告哈希](../support/results.json)

<a id="task-5bd94c415348"></a>

## PyTorch 分布式训练入门

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `torch_quick_start.py`<br>`92efde5b` · torchvision `42603011` · 本地 FashionMNIST<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · torchvision `42603011` · 本地 FashionMNIST | 基线 L1 失败<br>锁定版 92efde5b 真实 torchvision 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 真实 torchvision 通过 | Jittor 失败 (`258702`) · PyTorch 通过 (`258702`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 失败 · PyTorch 通过 · Slurm `304831`<br>Jittor 通过 · PyTorch 通过 · Slurm `304922` | 其他配置 |
| CUDA | L1 · `e05f8d44` · `torch_quick_start.py`<br>`92efde5b` · torchvision `42603011` · 本地 FashionMNIST<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · torchvision `42603011` · 本地 FashionMNIST | 基线 L1 失败<br>锁定版 92efde5b 真实 torchvision 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 真实 torchvision 通过 | Jittor 失败 (`258703`) · PyTorch 通过 (`258703`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 失败 · PyTorch 通过 · Slurm `304830`<br>Jittor 通过 · PyTorch 通过 · Slurm `304963` | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/torch_quick_start.py)

<a id="task-2c4f93f7e272"></a>

## 分布式图像分类训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `torch_fashion_mnist_example.py`<br>`92efde5b` · torchvision `42603011` · 本地 FashionMNIST<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · torchvision `42603011` · 本地 FashionMNIST | 基线 L1 失败<br>锁定版 92efde5b 真实 torchvision 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 真实 torchvision 通过 | Jittor 失败 (`258702`) · PyTorch 通过 (`258702`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 失败 · PyTorch 通过 · Slurm `304831`<br>Jittor 通过 · PyTorch 通过 · Slurm `304922` | 其他配置 |
| CUDA | L1 · `e05f8d44` · `torch_fashion_mnist_example.py`<br>`92efde5b` · torchvision `42603011` · 本地 FashionMNIST<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · torchvision `42603011` · 本地 FashionMNIST | 基线 L1 失败<br>锁定版 92efde5b 真实 torchvision 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 真实 torchvision 通过 | Jittor 失败 (`258703`) · PyTorch 通过 (`258703`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 失败 · PyTorch 通过 · Slurm `304830`<br>Jittor 通过 · PyTorch 通过 · Slurm `304963` | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/torch_fashion_mnist_example.py)

<a id="task-54012e160ae1"></a>

## 超参数搜索入门

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | `--smoke-test`，10 次试验，每次 5 条报告<br>L1 · `e05f8d44` · `tune_basic_example.py` | 锁定版部分验证<br>L1 通过 | L1 · jittor 最优 `mean_loss=-7.08734297` · torch 最优 `mean_loss=-7.08734297` · Slurm `312910`<br>Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 模型训练及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/tune_basic_example.py)

<a id="task-b5fdc532326a"></a>

## PyTorch 模型调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `mnist_pytorch.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `mnist_pytorch.py` | L1 通过 | Jittor 通过 (`258703`) · PyTorch 通过 (`258703`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/mnist_pytorch.py)

<a id="task-16f5a30fa9ea"></a>

## 分布式训练与 Tune 集成

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tune_torch_regression_example.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `tune_torch_regression_example.py` | L1 通过 | Jittor 通过 (`258703`) · PyTorch 通过 (`258703`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/tune_torch_regression_example.py)

<a id="task-985bb70c8b7a"></a>

## Transformers 分布式训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `transformers_torch_trainer_basic.py`<br>`92efde5b` · 小型 BERT、合成文本、两个训练进程、3 步及检查点<br>`2f78cfaa` · 小型 BERT、合成文本、两个训练进程、3 步及检查点 | 基线 L1 失败<br>锁定版 92efde5b 小型 BERT 通过<br>2f78cfaa 小型 BERT 通过 | Jittor 失败 (`258702`) · PyTorch 通过 (`258702`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 通过 · PyTorch 通过 · Slurm `304831` | 其他配置 |
| CUDA | L1 · `e05f8d44` · `transformers_torch_trainer_basic.py`<br>`92efde5b` · 小型 BERT、合成文本、两个训练进程、3 步及检查点<br>`2f78cfaa` · 小型 BERT、合成文本、两个训练进程、3 步及检查点 | 基线 L1 失败<br>锁定版 92efde5b 小型 BERT 通过<br>2f78cfaa 小型 BERT 通过 | Jittor 失败 (`258703`) · PyTorch 通过 (`258703`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 通过 · PyTorch 通过 · Slurm `304830` | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/transformers)

<a id="task-2270a286ec5e"></a>

## Ray Data 数据集与批处理入门

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 4 个 CPU 槽位，1 次 Tune 试验读取 `ray.data.range(10)`<br>L1 · `e05f8d44` · `key_concepts.py` | 锁定版部分验证<br>L1 通过 | L1 · 两套环境均完整读取 0–9 共 10 行，每行一次 · Slurm `312910`<br>Jittor 通过 (`259692`) · PyTorch 通过 (`259692`) | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/doc_code/key_concepts.py)

<a id="task-58152f42e8bf"></a>

## 数据预处理与特征变换

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 官方分片、缩放、缺失值填补、自定义变换和列拼接片段<br>L1 · `e05f8d44` · `preprocessors.py` | 锁定版部分验证<br>L1 通过 | L1 · 两套环境各通过 9/9 项检查 · Slurm `312910`<br>Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | XGBoost 训练段及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/doc_code/preprocessors.py)

<a id="task-3e8d19ef599a"></a>

## Serve 部署入门

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `quickstart.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/quickstart.py)

<a id="task-77297bf16356"></a>

## Transformers 生成与翻译服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `translator_example.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `translator_example.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/transformers_example.py)

<a id="task-d2161a2572e1"></a>

## Whisper 语音识别服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `whisper_example.py` | L1 通过† | Jittor 通过 (`258704`) · PyTorch 通过 (`261506`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/whisper_example.py)

<a id="task-2c61083cfd99"></a>

## 服务动态批处理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `batching_guide.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/batching_guide.py)

<a id="task-acf30101121c"></a>

## 生成结果流式服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `streaming_tutorial.py`<br>`92efde5b` · 小型 GPT-2，离线随机权重，验证 HTTP 200 和流式响应分块，不评估模型质量<br>`90c501d0` · 小型 GPT-2，离线随机权重，验证 HTTP 200 和流式响应分块，不评估模型质量<br>`2f78cfaa` · 小型 GPT-2，离线随机权重，验证 HTTP 200 和流式响应分块，不评估模型质量 | 基线 L1 通过<br>锁定版 92efde5b 小型 GPT-2 通过<br>90c501d0 小型 GPT-2 通过<br>2f78cfaa 小型 GPT-2 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 通过 · PyTorch 通过 · Slurm `305258`<br>Jittor 通过 · PyTorch 通过 · Slurm `304831` | 其他配置 |
| CUDA | L1 · `e05f8d44` · `streaming_tutorial.py`<br>`92efde5b` · 小型 GPT-2，离线随机权重，验证 HTTP 200 和流式响应分块，不评估模型质量<br>`90c501d0` · 小型 GPT-2，离线随机权重，验证 HTTP 200 和流式响应分块，不评估模型质量<br>`2f78cfaa` · 小型 GPT-2，离线随机权重，验证 HTTP 200 和流式响应分块，不评估模型质量 | 基线 L1 失败<br>锁定版 92efde5b 小型 GPT-2 通过<br>90c501d0 小型 GPT-2 通过<br>2f78cfaa 小型 GPT-2 失败 | Jittor 失败 (`258704`) · PyTorch 通过 (`258704`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 通过 · PyTorch 通过 · Slurm `305295`<br>Jittor 失败 · PyTorch 通过 · Slurm `304830` | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/streaming_tutorial.py)

<a id="task-642d2e4e64d1"></a>

## 图像分类批量推理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `huggingface_vit_batch_prediction.ipynb` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `huggingface_vit_batch_prediction.ipynb` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/examples/pytorch_resnet_batch_prediction.ipynb)

<a id="task-714564f3dc09"></a>

## 目标检测批量推理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `batch_inference_object_detection.ipynb`<br>`92efde5b` · 4 张合成图、随机权重、缩放至 64、显式绑定 Jittor 视觉算子<br>`2f78cfaa` · 4 张合成图、随机权重、缩放至 64、显式绑定 Jittor 视觉算子 | 基线 L1 失败<br>锁定版 92efde5b 离线检测 通过<br>2f78cfaa 离线检测 通过 | Jittor 失败 (`258702`) · PyTorch 通过 (`258702`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 通过 · PyTorch 通过 · Slurm `304831` | 其他配置 |
| CUDA | L1 · `e05f8d44` · `batch_inference_object_detection.ipynb`<br>`92efde5b` · 4 张合成图、随机权重、缩放至 64、显式绑定 Jittor 视觉算子<br>`2f78cfaa` · 4 张合成图、随机权重、缩放至 64、显式绑定 Jittor 视觉算子 | 基线 L1 失败<br>锁定版 92efde5b 离线检测 通过<br>2f78cfaa 离线检测 通过 | Jittor 失败 (`258704`) · PyTorch 通过 (`258704`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 通过 · PyTorch 通过 · Slurm `304830` | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/examples/batch_inference_object_detection.ipynb)

<a id="task-4f3a0203cd00"></a>

## vLLM 文本生成服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `vllm_example.py` | L1 前置阻塞 | Jittor 前置阻塞 (`258704`) · PyTorch 前置阻塞 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/vllm_example.py)

<a id="task-1a331d320704"></a>

## 文本分类服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `distilbert.py`<br>`92efde5b` · 小型 DistilBERT，离线随机权重，验证 HTTP 200 和分类标签和分数范围，不评估模型质量<br>`90c501d0` · 小型 DistilBERT，离线随机权重，验证 HTTP 200 和分类标签和分数范围，不评估模型质量<br>`2f78cfaa` · 小型 DistilBERT，离线随机权重，验证 HTTP 200 和分类标签和分数范围，不评估模型质量 | 基线 L1 通过<br>锁定版 92efde5b 小型 DistilBERT 通过<br>90c501d0 小型 DistilBERT 通过<br>2f78cfaa 小型 DistilBERT 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 通过 · PyTorch 通过 · Slurm `305258`<br>Jittor 通过 · PyTorch 通过 · Slurm `304831` | 其他配置 |
| CUDA | L1 · `e05f8d44` · `distilbert.py`<br>`92efde5b` · 小型 DistilBERT，离线随机权重，验证 HTTP 200 和分类标签和分数范围，不评估模型质量<br>`90c501d0` · 小型 DistilBERT，离线随机权重，验证 HTTP 200 和分类标签和分数范围，不评估模型质量<br>`2f78cfaa` · 小型 DistilBERT，离线随机权重，验证 HTTP 200 和分类标签和分数范围，不评估模型质量 | 基线 L1 失败<br>锁定版 92efde5b 小型 DistilBERT 通过<br>90c501d0 小型 DistilBERT 通过<br>2f78cfaa 小型 DistilBERT 失败 | Jittor 失败 (`258704`) · PyTorch 通过 (`258704`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 通过 · PyTorch 通过 · Slurm `305295`<br>Jittor 失败 · PyTorch 通过 · Slurm `304830` | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/distilbert.py)

<a id="task-7c84f7a7ade7"></a>

## 图像分类服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `image_classifier_example.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `image_classifier_example.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/resnet50_example.py)

<a id="task-c3f21dcec1dc"></a>

## 目标检测服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `object_detection.py` | L1 前置阻塞 | Jittor 前置阻塞 (`258704`) · PyTorch 前置阻塞 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/object_detection.py)

<a id="task-528fbb7f4a8e"></a>

## 图像生成服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `stable_diffusion.py` | L1 失败 | Jittor 失败 (`258704`) · PyTorch 失败 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/stable_diffusion.py)

<a id="task-9429675c2dfc"></a>

## 训练后策略推理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `policy_inference_after_training.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/inference)

<a id="task-bd790ba3eef1"></a>

## ASHA 异步早停调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `async_hyperband_example.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/async_hyperband_example.py)

<a id="task-8702accccfb5"></a>

## HyperBand 资源调度

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `hyperband_example.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/hyperband_example.py)

<a id="task-db13fda39a04"></a>

## Optuna 超参数搜索

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `optuna_example.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/optuna_example.py)

<a id="task-3e9de432c113"></a>

## HyperOpt 条件搜索空间

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `hyperopt_conditional_search_space_example.py` | L1 通过 | Jittor 通过 (`260942`) · PyTorch 通过 (`260942`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/hyperopt_conditional_search_space_example.py)

<a id="task-67d76eed050d"></a>

## 贝叶斯优化搜索

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `bayesopt_example.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/bayesopt_example.py)

<a id="task-a924e3d86df8"></a>

## Ax 实验搜索

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ax_example.py`<br>`92efde5b` · Ax 搜索，10 次试验<br>`5683a577` · Ax 搜索，10 次试验<br>`2f78cfaa` · Ax 搜索，10 次试验 | 基线 L1 失败<br>锁定版 92efde5b Ax 搜索 失败<br>5683a577 Ax 搜索 失败<br>2f78cfaa Ax 搜索 失败 | Jittor 失败 (`261706`) · PyTorch 通过 (`261706`)<br>Jittor 失败 · PyTorch 通过 · Slurm `312910`<br>Jittor 失败 · PyTorch 通过 · Slurm `306576`<br>Jittor 失败 · PyTorch 通过 · Slurm `304831` | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/ax_example.py)

<a id="task-5371a6d2b070"></a>

## BOHB 调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `bohb_example.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/bohb_example.py)

<a id="task-f26aa943f24e"></a>

## Nevergrad 无梯度搜索

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `nevergrad_example.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/nevergrad_example.py)

<a id="task-bd186b5f45aa"></a>

## PBT 群体训练调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pbt_example.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pbt_example.py)

<a id="task-c3050f68e51a"></a>

## PB2 群体贝叶斯调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pb2_example.py` | L1 通过 | Jittor 通过 (`261506`) · PyTorch 通过 (`261506`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pb2_example.py)

<a id="task-7f855888ee85"></a>

## 调参检查点保存与恢复

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_func_checkpointing.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/custom_func_checkpointing.py)

<a id="task-b9d6056900f8"></a>

## 调参日志记录

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `logging_example.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/logging_example.py)

<a id="task-c23358f76fd4"></a>

## MLflow 实验跟踪

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `mlflow_example.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/mlflow_example.py)

<a id="task-119542a936e6"></a>

## Accelerate 分布式训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `accelerate_torch_trainer.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `accelerate_torch_trainer.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/accelerate)

<a id="task-745ebfae204a"></a>

## DeepSpeed 分布式训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `deepspeed_torch_trainer.py` | L1 前置阻塞 | Jittor 前置阻塞 (`259195`) · PyTorch 通过 (`261594`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/deepspeed)

<a id="task-56691f8ee810"></a>

## 自定义数据源

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_datasource_example.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/doc_code/custom_datasource_example.py)

<a id="task-26df02d9899c"></a>

## WandB 训练实验跟踪

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `lightning_exp_tracking_wandb.py` | L1 前置阻塞 | Jittor 前置阻塞 (`258702`) · PyTorch 前置阻塞 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/lightning_exp_tracking_wandb.py)

<a id="task-f3a70e69fddc"></a>

## TensorBoard 训练监控

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `lightning_exp_tracking_tensorboard.py`<br>`92efde5b` · Lightning TensorBoard，两个 CPU 训练进程，5 轮<br>`5683a577` · Lightning TensorBoard，两个 CPU 训练进程，5 轮<br>`2f78cfaa` · Lightning TensorBoard，两个 CPU 训练进程，5 轮 | 基线 L1 失败<br>锁定版 92efde5b 双进程训练 通过<br>5683a577 双进程训练 通过<br>2f78cfaa 双进程训练 失败 | Jittor 失败 (`261061`) · PyTorch 通过 (`261061`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 通过 · PyTorch 通过 · Slurm `306576`<br>Jittor 失败 · PyTorch 通过 · Slurm `304831` | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/lightning_exp_tracking_tensorboard.py)

<a id="task-7266365922c5"></a>

## Comet 训练实验跟踪

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `lightning_exp_tracking_comet.py` | L1 前置阻塞 | Jittor 前置阻塞 (`258702`) · PyTorch 前置阻塞 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/lightning_exp_tracking_comet.py)

<a id="task-bf570eb990e9"></a>

## 自定义分布式 Trainer

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_trainer.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/air/examples/custom_trainer.py)

<a id="task-a28e0448ef29"></a>

## 多模型复用服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `multiplexed.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/multiplexed.py)

<a id="task-8a8448f3fa48"></a>

## FastAPI 服务接入

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `fastapi_example.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/fastapi_example.py)

<a id="task-3e4462c37adc"></a>

## Gradio 交互服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `gradio-integration.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/gradio-integration.py)

<a id="task-69edc79509b5"></a>

## HTTP 请求与连接管理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `http_guide.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/http_guide/http_guide.py)

<a id="task-c27e5c6053b5"></a>

## HTTP 流式响应

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `streaming_example.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/http_guide/streaming_example.py)

<a id="task-20da4925ba18"></a>

## WebSocket 双向服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `websockets_example.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/http_guide/websockets_example.py)

<a id="task-1e30dd945e2e"></a>

## gRPC 服务接入

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `grpc_guide.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/grpc_proxy)

<a id="task-f780e03546c2"></a>

## 多模型服务组合

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `chaining_example.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/model_composition)

<a id="task-29463e4de389"></a>

## 参数化服务应用构建

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `app_builder.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/app_builder.py)

<a id="task-0fa7526b929d"></a>

## 服务部署配置与更新

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `model_deployment.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/configure_serve_deployment)

<a id="task-c9287a09ecca"></a>

## 模型服务自动扩缩容

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `autoscale_model_comp_example.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/autoscale_model_comp_example.py)

<a id="task-bf046db62fa8"></a>

## 自定义请求路由

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_request_router_app.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/custom_request_router_app.py)

<a id="task-ad0d28d40395"></a>

## 服务过载保护

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `load_shedding.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/load_shedding.py)

<a id="task-a3e46eb209aa"></a>

## 请求并发与超时管理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `requests_best_practices.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/requests_best_practices.py)

<a id="task-17d61160702f"></a>

## 服务故障恢复

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `sleepy_pid.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/fault_tolerance)

<a id="task-a4305125dd32"></a>

## 服务日志与指标监控

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_metric_snippet.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/monitoring)

<a id="task-174bff2acf45"></a>

## 部署依赖隔离

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `varying_deps.py` | L1 通过 | Jittor 通过 (`260942`) · PyTorch 通过 (`260942`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/varying_deps.py)

<a id="task-039bbc9f919e"></a>

## 文本分类生产部署

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `text_ml.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `text_ml.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/production_guide/text_ml.py)

<a id="task-26ecfe79692e"></a>

## Ray Client 远程调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `run_tune.py` | L1 失败 | Jittor 失败 (`260942`) · PyTorch 失败 (`260942`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/util/client/examples/run_tune.py)

<a id="task-5d51496fd1c1"></a>

## 强化学习训练指标采集

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_metrics_in_algorithm_training_step.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `custom_metrics_in_algorithm_training_step.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/metrics)

<a id="task-afc1fb2bfc9b"></a>

## 策略检查点保存与恢复

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `checkpoint_by_custom_criteria.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/checkpoints/continue_training_from_checkpoint.py)

<a id="task-a180813c0424"></a>

## 策略模型导出

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `onnx_torch_lstm.py` | L1 失败 | Jittor 失败 (`258702`) · PyTorch 失败 (`261506`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/checkpoints/cartpole_dqn_export.py)

<a id="task-6e3704a828fc"></a>

## 自定义 Gym 环境

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_gym_env.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `custom_gym_env.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/custom_gym_env.py)

<a id="task-7929d77180bd"></a>

## 环境渲染与录像

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `env_rendering_and_recording.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `env_rendering_and_recording.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/env_rendering_and_recording.py)

<a id="task-620d973022ef"></a>

## 异步环境向量化

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `async_gym_env_vectorization.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `async_gym_env_vectorization.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/async_gym_env_vectorization.py)

<a id="task-7a6b4ae8d0c5"></a>

## 多智能体环境动作调度

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `agents_act_in_sequence.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `agents_act_in_sequence.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/agents_act_in_sequence.py)

<a id="task-5cbd1b407e2d"></a>

## Protobuf 观测空间

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `env_w_protobuf_observations.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `env_w_protobuf_observations.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/env_w_protobuf_observations.py)

<a id="task-1e596e93c0cb"></a>

## 外部环境 TCP 接入

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `env_connecting_to_rllib_w_tcp_client.py` | L1 证据不足 | Jittor 证据不足 (`258702`) · PyTorch 证据不足 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `env_connecting_to_rllib_w_tcp_client.py` | L1 证据不足 | Jittor 证据不足 (`258704`) · PyTorch 证据不足 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/env_connecting_to_rllib_w_tcp_client.py)

<a id="task-7716848d945d"></a>

## Unity3D 仿真接入

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `unity3d_env_local.py` | L1 前置阻塞 | Jittor 前置阻塞 (`258702`) · PyTorch 前置阻塞 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/unity3d_env_local.py)

<a id="task-3c3e5ca4c072"></a>

## 多臂老虎机推荐环境

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `bandit_envs_recommender_system.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/classes/multi_agent/bandit_envs_recommender_system.py)

<a id="task-d873f1bc23de"></a>

## 自定义策略网络

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_lstm_rl_module.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `custom_lstm_rl_module.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/custom_cnn_rl_module.py)

<a id="task-1a8692e0bc24"></a>

## 策略动作掩码

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `action_masking_rl_module.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 通过 | Jittor 失败 (`258702`) · PyTorch 通过 (`258702`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 失败 · PyTorch 通过 · Slurm `304831`<br>Jittor 通过 · PyTorch 通过 · Slurm `304845` | 其他配置 |
| CUDA | L1 · `e05f8d44` · `action_masking_rl_module.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 通过 | Jittor 失败 (`258704`) · PyTorch 通过 (`258704`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 失败 · PyTorch 通过 · Slurm `304830`<br>Jittor 通过 · PyTorch 通过 · Slurm `304963` | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/action_masking_rl_module.py)

<a id="task-42257cdb709f"></a>

## 策略模块新接口迁移

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `migrate_modelv2_to_new_api_stack_by_config.py`<br>`92efde5b` · 策略迁移，回报阈值 350<br>`5683a577` · 策略迁移，回报阈值 350<br>`2f78cfaa` · 策略迁移，回报阈值 350 | 基线 L1 失败<br>锁定版 92efde5b 策略迁移 失败<br>5683a577 策略迁移 失败<br>2f78cfaa 策略迁移 失败 | Jittor 失败 (`258702`) · PyTorch 通过 (`258702`)<br>Jittor 失败 · PyTorch 通过 · Slurm `312910`<br>Jittor 失败 · PyTorch 通过 · Slurm `306733`<br>Jittor 失败 · PyTorch 通过 · Slurm `304831` | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/migrate_modelv2_to_new_api_stack_by_config.py)

<a id="task-abbfad5799f4"></a>

## 策略预训练与多智能体迁移

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pretraining_single_agent_training_multi_agent.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/pretraining_single_agent_training_multi_agent.py)

<a id="task-4acc5348affb"></a>

## 自定义观测预处理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `single_agent_observation_preprocessor.py`<br>`92efde5b` · 代表配置<br>`90c501d0` · 代表配置<br>`2f78cfaa` · 代表配置 | 基线 L1 失败<br>锁定版 92efde5b 代表配置 通过<br>90c501d0 代表配置 通过<br>2f78cfaa 代表配置 失败 | Jittor 失败 (`258702`) · PyTorch 通过 (`258702`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 通过 · PyTorch 通过 · Slurm `305258`<br>Jittor 失败 · PyTorch 通过 · Slurm `304831` | 其他配置 |
| CUDA | L1 · `e05f8d44` · `single_agent_observation_preprocessor.py`<br>`92efde5b` · 代表配置<br>`90c501d0` · 代表配置<br>`2f78cfaa` · 代表配置 | 基线 L1 失败<br>锁定版 92efde5b 代表配置 通过<br>90c501d0 代表配置 通过<br>2f78cfaa 代表配置 失败 | Jittor 失败 (`258704`) · PyTorch 通过 (`258704`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 通过 · PyTorch 通过 · Slurm `305295`<br>Jittor 失败 · PyTorch 通过 · Slurm `304830` | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/single_agent_observation_preprocessor.py)

<a id="task-ac76fdc4b5cb"></a>

## 字典观测展平

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `flatten_observations_dict_space.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `flatten_observations_dict_space.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/flatten_observations_dict_space.py)

<a id="task-dc308a3b7848"></a>

## 观测帧堆叠

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `frame_stacking.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 通过 | Jittor 失败 (`258702`) · PyTorch 通过 (`258702`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 失败 · PyTorch 通过 · Slurm `304831`<br>Jittor 通过 · PyTorch 通过 · Slurm `304845` | 其他配置 |
| CUDA | L1 · `e05f8d44` · `frame_stacking.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 通过 | Jittor 失败 (`258704`) · PyTorch 通过 (`258704`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 失败 · PyTorch 通过 · Slurm `304830`<br>Jittor 通过 · PyTorch 通过 · Slurm `304963` | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/frame_stacking.py)

<a id="task-3841760fff69"></a>

## 观测均值方差归一化

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `mean_std_filtering.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 通过 | Jittor 失败 (`258702`) · PyTorch 通过 (`258702`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 失败 · PyTorch 通过 · Slurm `304831`<br>Jittor 通过 · PyTorch 通过 · Slurm `304845` | 其他配置 |
| CUDA | L1 · `e05f8d44` · `mean_std_filtering.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 通过 | Jittor 失败 (`258704`) · PyTorch 通过 (`258704`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 失败 · PyTorch 通过 · Slurm `304830`<br>Jittor 通过 · PyTorch 通过 · Slurm `304963` | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/mean_std_filtering.py)

<a id="task-b736c79bfa12"></a>

## 历史动作与奖励连接

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `prev_actions_prev_rewards.py`<br>`92efde5b` · 代表配置<br>`90c501d0` · 代表配置<br>`2f78cfaa` · 代表配置 | 基线 L1 失败<br>锁定版 92efde5b 代表配置 通过<br>90c501d0 代表配置 通过<br>2f78cfaa 代表配置 失败 | Jittor 失败 (`258702`) · PyTorch 通过 (`258702`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 通过 · PyTorch 通过 · Slurm `305258`<br>Jittor 失败 · PyTorch 通过 · Slurm `304831` | 其他配置 |
| CUDA | L1 · `e05f8d44` · `prev_actions_prev_rewards.py`<br>`92efde5b` · 代表配置<br>`90c501d0` · 代表配置<br>`2f78cfaa` · 代表配置 | 基线 L1 失败<br>锁定版 92efde5b 代表配置 通过<br>90c501d0 代表配置 通过<br>2f78cfaa 代表配置 失败 | Jittor 失败 (`258704`) · PyTorch 通过 (`258704`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 通过 · PyTorch 通过 · Slurm `305295`<br>Jittor 失败 · PyTorch 通过 · Slurm `304830` | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/prev_actions_prev_rewards.py)

<a id="task-b103b2b57d27"></a>

## 自定义策略评估

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_evaluation.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `custom_evaluation.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/evaluation/custom_evaluation.py)

<a id="task-7ea2466117c4"></a>

## 训练并行策略评估

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `evaluation_parallel_to_training.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `evaluation_parallel_to_training.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/evaluation/evaluation_parallel_to_training.py)

<a id="task-626eb7bffacd"></a>

## 确定性采样与训练调试

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `deterministic_sampling_and_training.py` | L1 失败 | Jittor 失败 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `deterministic_sampling_and_training.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/debugging)

<a id="task-2ee1b30e6bfd"></a>

## PPO 策略模块加载

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ppo_load_rl_modules.py` | L1 失败 | Jittor 失败 (`258702`) · PyTorch 失败 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/ppo_load_rl_modules.py)

<a id="task-fc40a931c29b"></a>

## PPO 自定义损失

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ppo_with_custom_loss_fn.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `ppo_with_custom_loss_fn.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/ppo_with_custom_loss_fn.py)

<a id="task-fa097118776f"></a>

## PPO 学习率调度

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ppo_with_torch_lr_schedulers.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `ppo_with_torch_lr_schedulers.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/ppo_with_torch_lr_schedulers.py)

<a id="task-a0029bde30a8"></a>

## 价值函数独立优化器

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `separate_vf_lr_and_optimizer.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `separate_vf_lr_and_optimizer.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/separate_vf_lr_and_optimizer.py)

<a id="task-5fa0b5516a54"></a>

## 自回归动作建模

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `autoregressive_actions.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `autoregressive_actions.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/actions/autoregressive_actions.py)

<a id="task-6b9af67aefa6"></a>

## 自定义动作分布

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_action_distribution.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `custom_action_distribution.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/actions/custom_action_distribution.py)

<a id="task-edd70a936078"></a>

## 嵌套动作空间

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `nested_action_spaces.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `nested_action_spaces.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/actions/nested_action_spaces.py)

<a id="task-0aa74d037665"></a>

## 多智能体协同训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `multi_agent_cartpole.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `multi_agent_cartpole.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/multi_agent_cartpole.py)

<a id="task-420019f9182d"></a>

## 启发式与学习策略混合

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_heuristic_policy.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `custom_heuristic_policy.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/custom_heuristic_policy.py)

<a id="task-9779124ddd45"></a>

## PettingZoo 独立策略训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pettingzoo_independent_learning.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `pettingzoo_independent_learning.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/pettingzoo_independent_learning.py)

<a id="task-e81c19352e75"></a>

## PettingZoo 参数共享训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pettingzoo_parameter_sharing.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `pettingzoo_parameter_sharing.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/pettingzoo_parameter_sharing.py)

<a id="task-14543913c55c"></a>

## OpenSpiel 自博弈

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `self_play_with_open_spiel.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `self_play_with_open_spiel.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/self_play_with_open_spiel.py)

<a id="task-d192ed346c2f"></a>

## 集中式 Critic 训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `centralized_critic.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/centralized_critic.py)

<a id="task-54daa00d7612"></a>

## 经验回放缓冲区

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `replay_buffer_api.py` | L1 失败 | Jittor 失败 (`258702`) · PyTorch 失败 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/replay_buffer_api.py)

<a id="task-06f12d2691be"></a>

## 离线经验数据采集

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `cartpole_recording.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/cartpole_recording.py)

<a id="task-295f8eecb4b0"></a>

## 自定义离线训练输入

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_input_api.py` | L1 失败 | Jittor 失败 (`258702`) · PyTorch 失败 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/custom_input_api.py)

<a id="task-e4f17d8f4722"></a>

## 离线强化学习

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `offline_rl.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 通过 | Jittor 失败 (`258702`) · PyTorch 通过 (`258702`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 失败 · PyTorch 通过 · Slurm `304831`<br>Jittor 通过 · PyTorch 通过 · Slurm `304845` | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/offline_rl.py)

<a id="task-70417023bb7c"></a>

## 行为克隆与 PPO 微调

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `train_w_bc_finetune_w_ppo.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`5683a577` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 失败<br>5683a577 显式激活层 失败<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 失败 | Jittor 失败 (`258702`) · PyTorch 通过 (`258702`)<br>Jittor 失败 · PyTorch 通过 · Slurm `312910`<br>Jittor 失败 · PyTorch 通过 · Slurm `306733`<br>Jittor 失败 · PyTorch 通过 · Slurm `304831`<br>Jittor 失败 · PyTorch 通过 · Slurm `305135` | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/train_w_bc_finetune_w_ppo.py)

<a id="task-5c52a8fd6591"></a>

## 强化学习实验定制

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_experiment.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_tune/custom_experiment.py)

<a id="task-725e79737c9c"></a>

## 强化学习日志定制

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_logger.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_tune/custom_logger.py)

<a id="task-7dca7e3403b5"></a>

## 强化学习进度监控

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_progress_reporter.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_tune/custom_progress_reporter.py)

<a id="task-eda48d072fe8"></a>

## 策略混合精度训练与推理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `float16_training_and_inference.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/gpus/float16_training_and_inference.py)

<a id="task-f39d6dd959e6"></a>

## 学习器 GPU 资源分配

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `fractional_gpus_per_learner.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/gpus/fractional_gpus_per_learner.py)

<a id="task-a9365ee95fe5"></a>

## 环境采样器 GPU 分配

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `gpus_on_env_runners.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/gpus/gpus_on_env_runners.py)

<a id="task-a6a410ef61ee"></a>

## 环境故障恢复

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `crashing_and_stalling_env.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `crashing_and_stalling_env.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/fault_tolerance)

<a id="task-a6abf5696aeb"></a>

## NCCL AllReduce 集合通信

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `nccl_allreduce_example.py` | L1 通过† | Jittor 通过 (`259417`) · PyTorch 通过 (`259417`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/util/collective/examples/nccl_allreduce_example.py)

<a id="task-391af94c8653"></a>

## NCCL 点对点通信

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `nccl_p2p_example_multigpu.py` | L1 通过† | Jittor 通过 (`259417`) · PyTorch 通过 (`259417`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/util/collective/examples/nccl_p2p_example_multigpu.py)

<a id="task-abee7eb5219c"></a>

## 强化学习策略服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ray_serve_with_rllib.py` | L1 通过 | Jittor 通过 (`260942`) · PyTorch 通过 (`260942`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_serve)

<a id="task-0788cd878e68"></a>

## 图神经网络分布式训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `distributed_sage_example.py` | L1 失败 | Jittor 失败 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch_geometric)

<a id="task-25fb327ada9e"></a>

## Transformer PBT 调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pbt_transformers.py` | L1 失败 | Jittor 失败 (`258702`) · PyTorch 失败 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pbt_transformers)

<a id="task-0b1cb409cce7"></a>

## DCGAN PBT 调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pbt_dcgan_mnist_func.py` | L1 失败 | Jittor 失败 (`258702`) · PyTorch 失败 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pbt_dcgan_mnist)

<a id="task-ebf3b19687c6"></a>

## Lightning 模型调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `mnist_ptl_mini.py`<br>`92efde5b` · Lightning Tune，合成灰度图（训练 128 张、测试 64 张），1 次试验，1 轮<br>`5683a577` · Lightning Tune，合成灰度图（训练 128 张、测试 64 张），1 次试验，1 轮<br>`2f78cfaa` · Lightning Tune，合成灰度图（训练 128 张、测试 64 张），1 次试验，1 轮 | 基线 L1 失败<br>锁定版 92efde5b 合成数据 失败<br>5683a577 合成数据 失败<br>2f78cfaa 合成数据 失败 | Jittor 失败 (`260942`) · PyTorch 通过 (`260942`)<br>Jittor 失败 · PyTorch 通过 · Slurm `312910`<br>Jittor 失败 · PyTorch 通过 · Slurm `306576`<br>Jittor 失败 · PyTorch 通过 · Slurm `304831` | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/mnist_ptl_mini.py)

<a id="task-5a5bd1da60d1"></a>

## LightGBM 模型调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `lightgbm_example.py` | L1 通过† | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/lightgbm_example.py)

<a id="task-08406c58aaee"></a>

## XGBoost 模型调参与资源调整

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `xgboost_example.py` | L1 通过† | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/xgboost_example.py)

<a id="task-d16885483234"></a>

## TensorFlow 分布式训练入门

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tensorflow_quick_start.py` | L1 通过† | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tensorflow_quick_start.py)

<a id="task-aff3e150c344"></a>

## TensorFlow 图像分类训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tensorflow_mnist_example.py` | L1 通过† | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tensorflow_mnist_example.py)

<a id="task-e855eede94fb"></a>

## TensorFlow 自编码器训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tensorflow_autoencoder_example.py` | L1 失败 | Jittor 失败 (`258702`) · PyTorch 失败 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tensorflow_autoencoder_example.py)

<a id="task-ac5e8a48e2f1"></a>

## TensorFlow 分布式训练调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tune_tensorflow_mnist_example.py` | L1 通过† | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tune_tensorflow_mnist_example.py)

<a id="task-0b0d4bb11e1e"></a>

## TensorFlow 与 Keras 模型调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tf_mnist_example.py` | L1 通过† | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/tf_mnist_example.py)

<a id="task-d610dc6e5fd9"></a>

## Horovod 分布式训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `horovod_pytorch_example.py` | L1 前置阻塞 | Jittor 前置阻塞 (`258702`) · PyTorch 通过 (`263161`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `horovod_pytorch_example.py` | L1 前置阻塞 | Jittor 前置阻塞 (`258703`) · PyTorch 通过 (`263161`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/horovod/horovod_pytorch_example.py)

<a id="task-0cb51454076f"></a>

## Horovod 训练调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `horovod_tune_example.py` | L1 前置阻塞 | Jittor 前置阻塞 (`258702`) · PyTorch 通过 (`263161`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `horovod_tune_example.py` | L1 前置阻塞 | Jittor 前置阻塞 (`258703`) · PyTorch 通过 (`263161`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/horovod/horovod_tune_example.py)

<a id="task-2b14d825d5f6"></a>

## AWS Neuron 模型服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/aws_neuron_core_inference_serve.py)

<a id="task-fcdaa89d8dc3"></a>

## 自定义 VPG 算法

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `vpg_custom_algorithm.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `vpg_custom_algorithm.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/algorithms/vpg_custom_algorithm.py)

<a id="task-11db2d00e3ef"></a>

## 共享数据 Actor 的 APPO 算法

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `appo_custom_algorithm_w_shared_data_actor.py` | L1 通过 | Jittor 通过 (`261061`) · PyTorch 通过 (`261061`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `appo_custom_algorithm_w_shared_data_actor.py` | L1 通过 | Jittor 通过 (`261061`) · PyTorch 通过 (`261061`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/algorithms/appo_custom_algorithm_w_shared_data_actor.py)

<a id="task-22234902830e"></a>

## MAML 元学习

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `maml_lr_supervised_learning.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/algorithms/maml_lr_supervised_learning.py)

<a id="task-c1fe3a9af7b0"></a>

## 计数式探索奖励

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `count_based_curiosity.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `count_based_curiosity.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curiosity/count_based_curiosity.py)

<a id="task-4f2c75d6ee0d"></a>

## 距离式探索奖励

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `euclidian_distance_based_curiosity.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `euclidian_distance_based_curiosity.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curiosity/euclidian_distance_based_curiosity.py)

<a id="task-c511febc74e3"></a>

## 内在好奇心模型探索

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `intrinsic_curiosity_model_based_curiosity.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 通过 | Jittor 失败 (`258702`) · PyTorch 通过 (`258702`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 失败 · PyTorch 通过 · Slurm `304831`<br>Jittor 通过 · PyTorch 通过 · Slurm `304845` | 其他配置 |
| CUDA | L1 · `e05f8d44` · `intrinsic_curiosity_model_based_curiosity.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 通过 | Jittor 失败 (`258704`) · PyTorch 通过 (`258704`)<br>Jittor 通过 · PyTorch 通过 · Slurm `312910`<br>Jittor 失败 · PyTorch 通过 · Slurm `304830`<br>Jittor 通过 · PyTorch 通过 · Slurm `304963` | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curiosity/intrinsic_curiosity_model_based_curiosity.py)

<a id="task-af87df8a3b3c"></a>

## 课程学习

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `curriculum_learning.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `curriculum_learning.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curriculum)

<a id="task-ac7093851605"></a>

## 分层强化学习

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `hierarchical_training.py` | L1 通过 | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `hierarchical_training.py` | L1 通过 | Jittor 通过 (`258704`) · PyTorch 通过 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/hierarchical)

<a id="task-35fac7b314d6"></a>

## 无人机航点控制

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `quadx_waypoints.py` | L1 失败 | Jittor 失败 (`258702`) · PyTorch 失败 (`258702`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `quadx_waypoints.py` | L1 失败 | Jittor 失败 (`258704`) · PyTorch 失败 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/quadx_waypoints.py)

<a id="task-041e3f380891"></a>

## 训练数据预取与传输测速

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `auto_pipeline_for_host_to_device_data_transfer.py` | L1 失败 | Jittor 失败 (`258704`) · PyTorch 失败 (`258704`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/torch_data_prefetch_benchmark)

<a id="task-e4904488ed7d"></a>

## Intel Gaudi 模型服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/intel_gaudi_inference_serve.py)

<a id="task-dda5fdd54e44"></a>

## Scikit-learn 模型服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `sklearn_quickstart.py` | L1 通过† | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/sklearn_quickstart.py)

<a id="task-1caf5e4bc21f"></a>

## TensorFlow 模型服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tutorial_tensorflow.py` | L1 通过† | Jittor 通过 (`258702`) · PyTorch 通过 (`258702`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/tutorial_tensorflow.py)

<a id="task-08f0e69257b4"></a>

## 旧版参数化动作空间

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `parametric_actions_cartpole.py` | L1 失败 | Jittor 失败 (`263159`) · PyTorch 失败 (`263159`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/parametric_actions_cartpole.py)

<a id="task-60584041fd3f"></a>

## 旧版注意力策略训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `attention_net_supervised.py` | L1 失败 | Jittor 失败 (`261506`) · PyTorch 失败 (`261506`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/attention_net_supervised.py)

<a id="task-590d78ddfdd2"></a>

## 旧版策略连接器推理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `run_connector_policy.py` | L1 通过 | Jittor 通过 (`261506`) · PyTorch 通过 (`261506`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/connectors/run_connector_policy.py)

<a id="task-67ccdaa5cdd5"></a>

## 旧版检查点自博弈

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `self_play_with_policy_checkpoint.py` | L1 失败 | Jittor 失败 (`261506`) · PyTorch 失败 (`261506`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/connectors/self_play_with_policy_checkpoint.py)

<a id="offline-training"></a>

## 本地训练对拍

[examples/offline_training.py](../examples/offline_training.py)

| 芯片 | 选定配置 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | float32, batch=4, width=2, 3 steps | 部分验证 | L3; max abs error=0; atol=1e-06, rtol=1e-05 | 分布式执行及其他规模/精度 |

CPU 复测 · `f722430a` · Slurm 300983 · L3 · n=60 · max abs error=0 · atol=1e-06, rtol=1e-05

<a id="execution-results"></a>

## 执行证据

- jittor CPU: 11/11 官方节点通过; upstream 2.48.0; framework 2.0.0; AMD EPYC 7763 64-Core Processor; SHA256 `4d81fa515c2c06c86e0fa01dc57ece19bc8a7c913cbcc72f6bc83543317bac8c`.
- torch CPU: 11/11 官方节点通过; upstream 2.48.0; framework 2.11.0+cu128; AMD EPYC 7763 64-Core Processor; SHA256 `c508e4dad1cc86a2654ae6d9aa17b710a1b77d14a16535755a6501c35c856eea`.
