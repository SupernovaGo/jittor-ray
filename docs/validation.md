# 验证记录

[中文](validation.md) · [English](validation.en.md)

[L1 示例对照表](l1-baseline.md) · 累计结果包含不同版本的配对复测。历史基线记录首次全量测试。

| 范围 | 环境 | CPU | CUDA | 所选设备均通过 |
|---|---|---:|---:|---:|
| 跨版本累计 | Jittor | 109/129 | 54/63 | 115/142 |
| 跨版本累计 | 原生 PyTorch | 113/129 | 57/63 | 120/142 |
| 历史基线 | Jittor | 93/129 | 42/63 | 97/142 |
| 历史基线 | 原生 PyTorch | 113/129 | 57/63 | 120/142 |

扣除 11 项外部框架环境检查后，累计通过数为 Jittor 104/131 · 原生 PyTorch 109/131。

历史基线来自实测提交 `e05f8d44`，源码与上游 [`307663f9`](https://github.com/Jittor/jittor/commit/307663f936ac0fbaad7082e2b486276901fd4a87) 一致。仅列基线结果时，仓库锁定版 `92efde5b` 在该设备上仍未验证。† 使用外部框架，仅验证环境。

`92efde5b` 复测 · 14/18 项在同一配置下，两端均通过全部所选设备。含显式配置和离线推理。单独统计，不改变 L1 基线总数。

`5683a577` 复测 · 1/5 项在同一配置下，两端均通过全部所选设备。单独统计，不改变 L1 基线总数。

`90c501d0` 复测 · 4/4 项在同一配置下，两端均通过全部所选设备。单独统计，不改变 L1 基线总数。

`2f78cfaa` 复测 · 9/18 项在同一配置下，两端均通过全部所选设备。含显式配置和离线推理。单独统计，不改变 L1 基线总数。

`c4d276d9` 复测 · 4/4 项在同一配置下，两端均通过全部所选设备。单独统计，不改变 L1 基线总数。

按建议实施优先级排序，优先完成上方任务。

[功能支持](support.md) · [验收标准](testing.md#acceptance-criteria)

<a id="unit-tests"></a>

## 单测

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 11 个官方节点 | 锁定版部分验证<br>f722430a 复测 11/11 | jittor: 11/11 通过; torch: 11/11 通过 | 其余官方测试及分布式 worker |
| CUDA | 单卡 17 项、双卡 6 项 | 锁定版阻塞<br>f722430a 复测 20/23 | 锁定版 Jittor · 20 通过，1 失败，2 跳过 | 其他配置 |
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

NVIDIA GeForce RTX 4090 (2 GPUs) · Driver 580.178.04

NVIDIA GeForce RTX 4090 (2 GPUs) · Driver 580.178.04 · Slurm 263590

Jittor 锁定版与复测版均未通过自动搬运的耗时断言。各自的独立检查中，手动搬运、关闭自动搬运、开启自动搬运各 10 次，30/30 个输出的设备、类型、形状和数值均符合预期。性能优化待处理。

[逐项结果和报告哈希](../support/results.json)

<a id="task-5bd94c415348"></a>

## PyTorch 分布式训练入门

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `torch_quick_start.py`<br>`92efde5b` · torchvision `42603011` · 本地 FashionMNIST<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · torchvision `42603011` · 本地 FashionMNIST<br>L2/L3 · `92efde5b` · FashionMNIST，每进程 64 张 · 4 个进程 · AMD EPYC 7763 64-Core Processor | 基线 L1 失败<br>锁定版 92efde5b 真实 torchvision 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 真实 torchvision 通过<br>FP32 L2/L3 通过 | Jittor 失败 (`032296d6ea57`) · PyTorch 通过 (`b200f068fe97`)<br>Jittor 通过 (`abdb6cff0ef1`) · PyTorch 通过 (`16d11fb7f09f`)<br>Jittor 失败 (`1f21967df3e2`) · PyTorch 通过 (`c95078b863f0`)<br>Jittor 通过 (`7edb31a6890b`) · PyTorch 通过 (`60e740f7d6dc`)<br>FP32 · 4.77e-07 / 8.2e-08 / 2.38e-07 · 所选路径不含恢复 · `5f44a46e404e` · [复现对照](quickstart.md#fashion)<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `torch_quick_start.py`<br>`92efde5b` · torchvision `42603011` · 本地 FashionMNIST<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · torchvision `42603011` · 本地 FashionMNIST<br>L2/L3 · `92efde5b` · FashionMNIST，每进程 64 张 · 2 个进程 · NVIDIA GeForce RTX 4090 | 基线 L1 失败<br>锁定版 92efde5b 真实 torchvision 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 真实 torchvision 通过<br>FP32 L2/L3 通过 | Jittor 失败 (`64287757e186`) · PyTorch 通过 (`453c7b67e57c`)<br>Jittor 通过 (`819ff86cae3c`) · PyTorch 通过 (`30c91db33542`)<br>Jittor 失败 (`8b8ceebc85be`) · PyTorch 通过 (`5973f4cf1a52`)<br>Jittor 通过 (`bba7e5cdb111`) · PyTorch 通过 (`f82ae9ff2df5`)<br>FP32 · 4.47e-08 / 4.47e-08 / 2.38e-07 · 所选路径不含恢复 · `087da79f5c34` · [复现对照](quickstart.md#fashion)<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](quickstart.md#fashion) · `examples/train_fashion_mnist.py --example quickstart`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/torch_quick_start.py)

<a id="task-2c4f93f7e272"></a>

## 分布式图像分类训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `torch_fashion_mnist_example.py`<br>`92efde5b` · torchvision `42603011` · 本地 FashionMNIST<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · torchvision `42603011` · 本地 FashionMNIST<br>L2/L3 · `92efde5b` · FashionMNIST，每进程 16 张，关闭 Dropout · 2 个进程 · AMD EPYC 7763 64-Core Processor | 基线 L1 失败<br>锁定版 92efde5b 真实 torchvision 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 真实 torchvision 通过<br>FP32 L2/L3 通过 | Jittor 失败 (`76da2a00ce7f`) · PyTorch 通过 (`db9bac6ae165`)<br>Jittor 通过 (`6199744d1ea6`) · PyTorch 通过 (`89fb1a1336be`)<br>Jittor 失败 (`fcc5ab84b978`) · PyTorch 通过 (`30d6bed53a02`)<br>Jittor 通过 (`e771cbc93b8f`) · PyTorch 通过 (`db42409139ca`)<br>FP32 · 2.38e-07 / 2.38e-07 / 2.38e-07 · 所选路径不含恢复 · `6896f6eea6e0` · [复现对照](quickstart.md#fashion)<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `torch_fashion_mnist_example.py`<br>`92efde5b` · torchvision `42603011` · 本地 FashionMNIST<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · torchvision `42603011` · 本地 FashionMNIST<br>L2/L3 · `92efde5b` · FashionMNIST，每进程 16 张，关闭 Dropout · 2 个进程 · NVIDIA GeForce RTX 4090 | 基线 L1 失败<br>锁定版 92efde5b 真实 torchvision 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 真实 torchvision 通过<br>FP32 L2/L3 通过 | Jittor 失败 (`0ef0c3082f70`) · PyTorch 通过 (`f44ce027a027`)<br>Jittor 通过 (`ef7eccbcbf48`) · PyTorch 通过 (`9163e69ff69a`)<br>Jittor 失败 (`3fff2e14bdb2`) · PyTorch 通过 (`dbbd368a5608`)<br>Jittor 通过 (`34a56cd86bb5`) · PyTorch 通过 (`1173116be12a`)<br>FP32 · 8.94e-08 / 8.94e-08 / 7.45e-08 · 所选路径不含恢复 · `7db71f784d6e` · [复现对照](quickstart.md#fashion)<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](quickstart.md#fashion) · `examples/train_fashion_mnist.py --example classification`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/torch_fashion_mnist_example.py)

<a id="task-54012e160ae1"></a>

## 超参数搜索入门

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | `--smoke-test`，10 次试验，每次 5 条报告<br>L1 · `e05f8d44` · `tune_basic_example.py` | 锁定版部分验证<br>L1 通过 | L1 · jittor 最优 `mean_loss=-7.08734297` · torch 最优 `mean_loss=-7.08734297` · jittor `2d058f1933cc` · torch `8f2166c17140`<br>Jittor 通过 (`12c096f46880`) · PyTorch 通过 (`98579dbf4213`) | 模型训练及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/tune_basic_example.py)

<a id="task-b5fdc532326a"></a>

## PyTorch 模型调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `mnist_pytorch.py`<br>L2/L3 · `92efde5b` · 单次 Tune 试验，MNIST，批量 16 · 1 个进程 · x86_64 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`9576aba61e76`) · PyTorch 通过 (`d4375742f627`)<br>FP32 · 4.77e-07 / 4.77e-07 / 5.96e-07 · 所选路径不含恢复 · `5d7f6f884746` · [运行当前配置](training.md) · `mnist_pytorch`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `mnist_pytorch.py`<br>L2/L3 · `92efde5b` · 单次 Tune 试验，MNIST，批量 16 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`3f00ad28e9c0`) · PyTorch 通过 (`fd84ea760aeb`)<br>FP32 · 2.24e-08 / 4.47e-08 / 5.96e-08 · 所选路径不含恢复 · `a1919861f0b9` · [运行当前配置](training.md) · `mnist_pytorch`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](offline-train.md) · `examples/tune_mnist.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/mnist_pytorch.py)

<a id="task-16f5a30fa9ea"></a>

## 分布式训练与 Tune 集成

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tune_torch_regression_example.py`<br>L2/L3 · `92efde5b` · 奇偶分片，每进程 4 条，SGD · 2 个进程 · x86_64 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`3aab0514ab08`) · PyTorch 通过 (`62536b442d58`)<br>FP32 · 1.19e-07 / 1.19e-07 / 4.47e-08 · 从第 2 步恢复并重放第 3 步 · `8731b38812d4` · [运行当前配置](training.md) · `tune_torch_regression_example`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `tune_torch_regression_example.py`<br>L2/L3 · `92efde5b` · 奇偶分片，每进程 4 条，SGD · 2 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`e04b4b60a286`) · PyTorch 通过 (`f126d6881ece`)<br>FP32 · 2.98e-08 / 1.49e-08 / 1.49e-08 · 从第 2 步恢复并重放第 3 步 · `f39cf342ca87` · [运行当前配置](training.md) · `tune_torch_regression_example`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](offline-train.md) · `examples/tune_regression.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/tune_torch_regression_example.py)

<a id="task-985bb70c8b7a"></a>

## Transformers 分布式训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `transformers_torch_trainer_basic.py`<br>`92efde5b` · 小型 BERT、合成文本、两个训练进程、3 步及检查点<br>`2f78cfaa` · 小型 BERT、合成文本、两个训练进程、3 步及检查点<br>L2/L3 · `92efde5b` · 小型 BERT，五分类，关闭 Dropout · 2 个进程 · x86_64 | 基线 L1 失败<br>锁定版 92efde5b 小型 BERT 通过<br>2f78cfaa 小型 BERT 通过<br>FP32 L2/L3 通过 | Jittor 失败 (`f453450f8a72`) · PyTorch 通过 (`8b8334fce235`)<br>Jittor 通过 (`add5fc0ba160`) · PyTorch 通过 (`8b8334fce235`)<br>Jittor 通过 (`844a53f970b4`) · PyTorch 通过 (`8b8334fce235`)<br>FP32 · 1.19e-07 / 1.49e-08 / 2.38e-07 · 仅恢复模型权重 · `12c2b3bda0c2` · [运行当前配置](training.md) · `transformers_torch_trainer_basic`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `transformers_torch_trainer_basic.py`<br>`92efde5b` · 小型 BERT、合成文本、两个训练进程、3 步及检查点<br>`2f78cfaa` · 小型 BERT、合成文本、两个训练进程、3 步及检查点<br>L2/L3 · `92efde5b` · 小型 BERT，五分类，关闭 Dropout · 2 个进程 · NVIDIA GeForce RTX 4090 | 基线 L1 失败<br>锁定版 92efde5b 小型 BERT 通过<br>2f78cfaa 小型 BERT 通过<br>FP32 L2/L3 通过 | Jittor 失败 (`83167f4b0789`) · PyTorch 通过 (`9e5c9ce6f516`)<br>Jittor 通过 (`8132f04b2fe7`) · PyTorch 通过 (`9e5c9ce6f516`)<br>Jittor 通过 (`7733f2bcb5c7`) · PyTorch 通过 (`9e5c9ce6f516`)<br>FP32 · 2.42e-08 / 3.82e-08 / 1.19e-07 · 仅恢复模型权重 · `51540d4cdc3a` · [运行当前配置](training.md) · `transformers_torch_trainer_basic`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](offline-train.md) · `examples/train_transformers.py`


[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/transformers)

<a id="task-2270a286ec5e"></a>

## Ray Data 数据集与批处理入门

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 4 个 CPU 槽位，1 次 Tune 试验读取 `ray.data.range(10)`<br>L1 · `e05f8d44` · `key_concepts.py` | 锁定版部分验证<br>L1 通过 | L1 · 两套环境均完整读取 0–9 共 10 行，每行一次 · jittor `3c84e86cda0c` · torch `a7937f354a09`<br>Jittor 通过 (`578432308172`) · PyTorch 通过 (`a56419ce246c`) | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/doc_code/key_concepts.py)

<a id="task-58152f42e8bf"></a>

## 数据预处理与特征变换

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | 官方分片、缩放、缺失值填补、自定义变换和列拼接片段<br>L1 · `e05f8d44` · `preprocessors.py` | 锁定版部分验证<br>L1 通过 | L1 · 两套环境各通过 9/9 项检查 · jittor `c5aecb9ebb0e` · torch `842b528c51a2`<br>Jittor 通过 (`2d1800362db6`) · PyTorch 通过 (`18936994bb44`) | XGBoost 训练段及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/doc_code/preprocessors.py)

<a id="task-3e8d19ef599a"></a>

## Serve 部署入门

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `quickstart.py` | L1 通过 | Jittor 通过 (`d07427fe2c7d`) · PyTorch 通过 (`f04d90b1f836`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/quickstart.py)

<a id="task-77297bf16356"></a>

## Transformers 生成与翻译服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `translator_example.py` | L1 通过 | Jittor 通过 (`cb3dca3e2ecb`) · PyTorch 通过 (`78fc2ffad829`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `translator_example.py` | L1 通过 | Jittor 通过 (`983f884a9fec`) · PyTorch 通过 (`81811bc0dd9c`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](workflows.md) · `examples/run_workflow.py translate`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/transformers_example.py)

<a id="task-d2161a2572e1"></a>

## Whisper 语音识别服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `whisper_example.py` | L1 通过† | Jittor 通过 (`66b64fc93d76`) · PyTorch 通过 (`d9dee123be13`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](workflows.md) · `examples/run_workflow.py whisper`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/whisper_example.py)

<a id="task-2c61083cfd99"></a>

## 服务动态批处理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `batching_guide.py` | L1 通过 | Jittor 通过 (`8bddd304a9ae`) · PyTorch 通过 (`d7ea430cbe25`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/batching_guide.py)

<a id="task-acf30101121c"></a>

## 生成结果流式服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `streaming_tutorial.py`<br>`92efde5b` · 小型 GPT-2，离线随机权重，验证 HTTP 200 和流式响应分块，不评估模型质量<br>`90c501d0` · 小型 GPT-2，离线随机权重，验证 HTTP 200 和流式响应分块，不评估模型质量<br>`2f78cfaa` · 小型 GPT-2，离线随机权重，验证 HTTP 200 和流式响应分块，不评估模型质量 | 基线 L1 通过<br>锁定版 92efde5b 小型 GPT-2 通过<br>90c501d0 小型 GPT-2 通过<br>2f78cfaa 小型 GPT-2 通过 | Jittor 通过 (`e9cd4f2b3c40`) · PyTorch 通过 (`263e20e93217`)<br>Jittor 通过 (`458fa9338e99`) · PyTorch 通过 (`bebd12a322c7`)<br>Jittor 通过 (`b067a27add8c`) · PyTorch 通过 (`852d2d2ecc49`)<br>Jittor 通过 (`14fa329c08c8`) · PyTorch 通过 (`fa4d4cf3f8a9`) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `streaming_tutorial.py`<br>`92efde5b` · 小型 GPT-2，离线随机权重，验证 HTTP 200 和流式响应分块，不评估模型质量<br>`90c501d0` · 小型 GPT-2，离线随机权重，验证 HTTP 200 和流式响应分块，不评估模型质量<br>`2f78cfaa` · 小型 GPT-2，离线随机权重，验证 HTTP 200 和流式响应分块，不评估模型质量 | 基线 L1 失败<br>锁定版 92efde5b 小型 GPT-2 通过<br>90c501d0 小型 GPT-2 通过<br>2f78cfaa 小型 GPT-2 失败 | Jittor 失败 (`3b383c9006c3`) · PyTorch 通过 (`f0b9a930e430`)<br>Jittor 通过 (`05c9e0479e3f`) · PyTorch 通过 (`652f636ce7c1`)<br>Jittor 通过 (`6e74d15f56e6`) · PyTorch 通过 (`0ba148be6600`)<br>Jittor 失败 (`f65809b97395`) · PyTorch 通过 (`a51731712d85`) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](workflows.md) · `examples/run_workflow.py stream`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/streaming_tutorial.py)

<a id="task-642d2e4e64d1"></a>

## 图像分类批量推理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `huggingface_vit_batch_prediction.ipynb` | L1 通过 | Jittor 通过 (`bbd11efafc0a`) · PyTorch 通过 (`767077ea19b8`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `huggingface_vit_batch_prediction.ipynb` | L1 通过 | Jittor 通过 (`f13bd35f5ad4`) · PyTorch 通过 (`de664fd3858f`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](ray-data-images.md) · `examples/ray_data_images.py classify`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/examples/pytorch_resnet_batch_prediction.ipynb)

<a id="task-714564f3dc09"></a>

## 目标检测批量推理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `batch_inference_object_detection.ipynb`<br>`92efde5b` · 4 张合成图、随机权重、缩放至 64、显式绑定 Jittor 视觉算子<br>`2f78cfaa` · 4 张合成图、随机权重、缩放至 64、显式绑定 Jittor 视觉算子 | 基线 L1 失败<br>锁定版 92efde5b 离线检测 通过<br>2f78cfaa 离线检测 通过 | Jittor 失败 (`1e77171ec52a`) · PyTorch 通过 (`32c999dd4402`)<br>Jittor 通过 (`1775a266d190`) · PyTorch 通过 (`5d3c203a3a02`)<br>Jittor 通过 (`12a022cdf800`) · PyTorch 通过 (`15b21d0c3feb`) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `batch_inference_object_detection.ipynb`<br>`92efde5b` · 4 张合成图、随机权重、缩放至 64、显式绑定 Jittor 视觉算子<br>`2f78cfaa` · 4 张合成图、随机权重、缩放至 64、显式绑定 Jittor 视觉算子 | 基线 L1 失败<br>锁定版 92efde5b 离线检测 通过<br>2f78cfaa 离线检测 通过 | Jittor 失败 (`2d7ad01281d0`) · PyTorch 通过 (`656c2518449b`)<br>Jittor 通过 (`46618987707d`) · PyTorch 通过 (`28f7decb2368`)<br>Jittor 通过 (`75ee899758bb`) · PyTorch 通过 (`101596a8d5ba`) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](quickstart.md#detection) · `examples/ray_data_detection.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/examples/batch_inference_object_detection.ipynb)

<a id="task-4f3a0203cd00"></a>

## vLLM 文本生成服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `vllm_example.py` | L1 前置阻塞 | Jittor 前置阻塞 (`27bf97ee03f3`) · PyTorch 前置阻塞 (`5b6bf1d0af8d`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/vllm_example.py)

<a id="task-1a331d320704"></a>

## 文本分类服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `distilbert.py`<br>`92efde5b` · 小型 DistilBERT，离线随机权重，验证 HTTP 200 和分类标签和分数范围，不评估模型质量<br>`90c501d0` · 小型 DistilBERT，离线随机权重，验证 HTTP 200 和分类标签和分数范围，不评估模型质量<br>`2f78cfaa` · 小型 DistilBERT，离线随机权重，验证 HTTP 200 和分类标签和分数范围，不评估模型质量 | 基线 L1 通过<br>锁定版 92efde5b 小型 DistilBERT 通过<br>90c501d0 小型 DistilBERT 通过<br>2f78cfaa 小型 DistilBERT 通过 | Jittor 通过 (`f6b78cefdffc`) · PyTorch 通过 (`bd37f15b9228`)<br>Jittor 通过 (`960e76084257`) · PyTorch 通过 (`783594747bd2`)<br>Jittor 通过 (`001e1173e4da`) · PyTorch 通过 (`a458c666135a`)<br>Jittor 通过 (`7d5385d311fb`) · PyTorch 通过 (`2eb2582f8c4c`) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `distilbert.py`<br>`92efde5b` · 小型 DistilBERT，离线随机权重，验证 HTTP 200 和分类标签和分数范围，不评估模型质量<br>`90c501d0` · 小型 DistilBERT，离线随机权重，验证 HTTP 200 和分类标签和分数范围，不评估模型质量<br>`2f78cfaa` · 小型 DistilBERT，离线随机权重，验证 HTTP 200 和分类标签和分数范围，不评估模型质量 | 基线 L1 失败<br>锁定版 92efde5b 小型 DistilBERT 通过<br>90c501d0 小型 DistilBERT 通过<br>2f78cfaa 小型 DistilBERT 失败 | Jittor 失败 (`630f5f11f9d6`) · PyTorch 通过 (`03a97b3b734d`)<br>Jittor 通过 (`72d776cea0cb`) · PyTorch 通过 (`1ae1e443a61a`)<br>Jittor 通过 (`9960877bcf8f`) · PyTorch 通过 (`6cf069a48afa`)<br>Jittor 失败 (`5a21a7ff8d1e`) · PyTorch 通过 (`d4069f9e5606`) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](workflows.md) · `examples/run_workflow.py sentiment`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/distilbert.py)

<a id="task-7c84f7a7ade7"></a>

## 图像分类服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `image_classifier_example.py` | L1 通过 | Jittor 通过 (`40e4ab5f7122`) · PyTorch 通过 (`b510cea6e2c7`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `image_classifier_example.py` | L1 通过 | Jittor 通过 (`23b56c69260d`) · PyTorch 通过 (`e4355c43d8eb`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](workflows.md) · `examples/run_workflow.py vision`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/resnet50_example.py)

<a id="task-c3f21dcec1dc"></a>

## 目标检测服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `object_detection.py` | L1 前置阻塞 | Jittor 前置阻塞 (`1d695a37f862`) · PyTorch 前置阻塞 (`bc8ecc0484df`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/object_detection.py)

<a id="task-528fbb7f4a8e"></a>

## 图像生成服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `stable_diffusion.py` | L1 失败 | Jittor 失败 (`d5f5cad89ebc`) · PyTorch 失败 (`94367b6bd3d4`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/stable_diffusion.py)

<a id="task-9429675c2dfc"></a>

## 训练后策略推理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `policy_inference_after_training.py` | L1 通过 | Jittor 通过 (`dbacbf8bb038`) · PyTorch 通过 (`91c3af4118e0`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/inference)

<a id="task-bd790ba3eef1"></a>

## ASHA 异步早停调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `async_hyperband_example.py` | L1 通过 | Jittor 通过 (`f44aafb9d053`) · PyTorch 通过 (`201a6d46d0c0`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/async_hyperband_example.py)

<a id="task-8702accccfb5"></a>

## HyperBand 资源调度

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `hyperband_example.py` | L1 通过 | Jittor 通过 (`04db8baa747b`) · PyTorch 通过 (`b7d9924d021e`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/hyperband_example.py)

<a id="task-db13fda39a04"></a>

## Optuna 超参数搜索

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `optuna_example.py` | L1 通过 | Jittor 通过 (`c40c3c70962d`) · PyTorch 通过 (`caebd33c57a7`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/optuna_example.py)

<a id="task-3e9de432c113"></a>

## HyperOpt 条件搜索空间

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `hyperopt_conditional_search_space_example.py` | L1 通过 | Jittor 通过 (`adbb4ac254c3`) · PyTorch 通过 (`7f3d54f1f183`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/hyperopt_conditional_search_space_example.py)

<a id="task-67d76eed050d"></a>

## 贝叶斯优化搜索

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `bayesopt_example.py` | L1 通过 | Jittor 通过 (`016795bbed65`) · PyTorch 通过 (`d9b499d3154e`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/bayesopt_example.py)

<a id="task-a924e3d86df8"></a>

## Ax 实验搜索

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ax_example.py`<br>`92efde5b` · Ax 搜索，10 次试验<br>`5683a577` · Ax 搜索，10 次试验<br>`2f78cfaa` · Ax 搜索，10 次试验<br>`c4d276d9` · Ax 搜索，10 次试验 | 基线 L1 失败<br>锁定版 92efde5b Ax 搜索 失败<br>5683a577 Ax 搜索 失败<br>2f78cfaa Ax 搜索 失败<br>c4d276d9 Ax 搜索 通过 | Jittor 失败 (`3afe92b1dd4b`) · PyTorch 通过 (`69ce2fb0f25b`)<br>Jittor 失败 (`5c22a63ed4bd`) · PyTorch 通过 (`1446bd55d733`)<br>Jittor 失败 (`2e5bd748c6ad`) · PyTorch 通过 (`a58c9f31a91c`)<br>Jittor 失败 (`46e03e401c70`) · PyTorch 通过 (`9b75426ee5cf`)<br>Jittor 通过 (`016ca7667131`) · PyTorch 通过 (`016ebaab145a`) | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/ax_example.py)

<a id="task-5371a6d2b070"></a>

## BOHB 调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `bohb_example.py` | L1 通过 | Jittor 通过 (`92674092dcc9`) · PyTorch 通过 (`7bc2a1541f9d`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/bohb_example.py)

<a id="task-f26aa943f24e"></a>

## Nevergrad 无梯度搜索

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `nevergrad_example.py` | L1 通过 | Jittor 通过 (`516b4fd2c2a9`) · PyTorch 通过 (`e922bb593041`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/nevergrad_example.py)

<a id="task-bd186b5f45aa"></a>

## PBT 群体训练调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pbt_example.py` | L1 通过 | Jittor 通过 (`90adbcbef4f4`) · PyTorch 通过 (`5e008af0cc55`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pbt_example.py)

<a id="task-c3050f68e51a"></a>

## PB2 群体贝叶斯调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pb2_example.py` | L1 通过 | Jittor 通过 (`b09af87e7597`) · PyTorch 通过 (`e965fd77d8d8`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pb2_example.py)

<a id="task-7f855888ee85"></a>

## 调参检查点保存与恢复

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_func_checkpointing.py` | L1 通过 | Jittor 通过 (`ebc6884c0910`) · PyTorch 通过 (`535352431b54`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/custom_func_checkpointing.py)

<a id="task-b9d6056900f8"></a>

## 调参日志记录

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `logging_example.py` | L1 通过 | Jittor 通过 (`66f3762bb812`) · PyTorch 通过 (`0b33adec9da5`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/logging_example.py)

<a id="task-c23358f76fd4"></a>

## MLflow 实验跟踪

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `mlflow_example.py` | L1 通过 | Jittor 通过 (`a048f89c52e6`) · PyTorch 通过 (`9637ef7c44c5`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/mlflow_example.py)

<a id="task-119542a936e6"></a>

## Accelerate 分布式训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `accelerate_torch_trainer.py`<br>L2/L3 · `92efde5b` · 小型 BERT，二分类，关闭 Dropout · 1 个进程 · x86_64 | L1 通过<br>FP32 L2/L3 阻塞 | Jittor 通过 (`2e559692ab85`) · PyTorch 通过 (`5b1c0272c45d`)<br>FP32 · 1.63e-08 / 1.63e-08 / 2.21e-08 · 保存整模型失败，未恢复 · `ab6ea66dbe9e`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `accelerate_torch_trainer.py`<br>L2/L3 · `92efde5b` · 小型 BERT，二分类，关闭 Dropout · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 阻塞 | Jittor 通过 (`d3c3ad34fb9a`) · PyTorch 通过 (`78985ec385c7`)<br>FP32 · 2.06e-08 / 2.05e-08 / 2.24e-08 · 保存整模型失败，未恢复 · `e9b1ebe096f6`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](workflows.md) · `examples/run_workflow.py accelerate`


[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/accelerate)

<a id="task-745ebfae204a"></a>

## DeepSpeed 分布式训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `deepspeed_torch_trainer.py` | L1 前置阻塞 | Jittor 前置阻塞 (`6dba2fae67e8`) · PyTorch 通过 (`4d5be021234c`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/deepspeed)

<a id="task-56691f8ee810"></a>

## 自定义数据源

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_datasource_example.py` | L1 通过 | Jittor 通过 (`a9205cd46a66`) · PyTorch 通过 (`f3b6773bf0f3`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](ray-data-images.md) · `examples/ray_data_images.py roundtrip`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/doc_code/custom_datasource_example.py)

<a id="task-26df02d9899c"></a>

## WandB 训练实验跟踪

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `lightning_exp_tracking_wandb.py` | L1 前置阻塞 | Jittor 前置阻塞 (`fa6affd85410`) · PyTorch 前置阻塞 (`b4db30594efb`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/lightning_exp_tracking_wandb.py)

<a id="task-f3a70e69fddc"></a>

## TensorBoard 训练监控

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `lightning_exp_tracking_tensorboard.py`<br>`92efde5b` · Lightning TensorBoard，两个 CPU 训练进程，5 轮<br>`5683a577` · Lightning TensorBoard，两个 CPU 训练进程，5 轮<br>`2f78cfaa` · Lightning TensorBoard，两个 CPU 训练进程，5 轮<br>L2/L3 · `92efde5b` · Lightning 2.2.5，固定样本与 TensorBoard 损失 · 2 个进程 · x86_64 | 基线 L1 失败<br>锁定版 92efde5b 双进程训练 通过<br>5683a577 双进程训练 通过<br>2f78cfaa 双进程训练 失败<br>FP32 L2/L3 通过 | Jittor 失败 (`7aa8f9edca9f`) · PyTorch 通过 (`9a21eae802eb`)<br>Jittor 通过 (`ba23c85bbdc3`) · PyTorch 通过 (`631d39d564f6`)<br>Jittor 通过 (`1d074b285332`) · PyTorch 通过 (`37920425fb6a`)<br>Jittor 失败 (`da7dbf84ee01`) · PyTorch 通过 (`228afb89e416`)<br>FP32 · 1.49e-08 / 3.63e-08 / 4.47e-08 · 仅恢复模型权重 · `c40aaafcc345` · [运行当前配置](training.md) · `lightning_exp_tracking_tensorboard`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](quickstart.md#lightning) · `examples/lightning_tensorboard.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/lightning_exp_tracking_tensorboard.py)

<a id="task-7266365922c5"></a>

## Comet 训练实验跟踪

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `lightning_exp_tracking_comet.py` | L1 前置阻塞 | Jittor 前置阻塞 (`2e504413bd3f`) · PyTorch 前置阻塞 (`bc07d12bbdf3`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/lightning_exp_tracking_comet.py)

<a id="task-bf570eb990e9"></a>

## 自定义分布式 Trainer

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_trainer.py`<br>L2/L3 · `92efde5b` · 三行数据，线性模型，保留 MSE 广播 · 1 个进程 · x86_64 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`887751e76f3f`) · PyTorch 通过 (`57efed85cf66`)<br>FP32 · 0 / 0 / 0 · 所选路径不含恢复 · `af7522b32fdd` · [运行当前配置](training.md) · `custom_trainer`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/air/examples/custom_trainer.py)

<a id="task-a28e0448ef29"></a>

## 多模型复用服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `multiplexed.py` | L1 通过 | Jittor 通过 (`6961373a70dc`) · PyTorch 通过 (`0fa9b84762c1`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](workflows.md) · `examples/run_workflow.py multiplex`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/multiplexed.py)

<a id="task-8a8448f3fa48"></a>

## FastAPI 服务接入

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `fastapi_example.py` | L1 通过 | Jittor 通过 (`baee1ee87fa0`) · PyTorch 通过 (`a722728096c9`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/fastapi_example.py)

<a id="task-3e4462c37adc"></a>

## Gradio 交互服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `gradio-integration.py` | L1 通过 | Jittor 通过 (`c5bf0e8e78e1`) · PyTorch 通过 (`ef17a5db59ef`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](workflows.md) · `examples/run_workflow.py gradio`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/gradio-integration.py)

<a id="task-69edc79509b5"></a>

## HTTP 请求与连接管理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `http_guide.py` | L1 通过 | Jittor 通过 (`f7f2b84b141c`) · PyTorch 通过 (`b0144361f81d`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/http_guide/http_guide.py)

<a id="task-c27e5c6053b5"></a>

## HTTP 流式响应

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `streaming_example.py` | L1 通过 | Jittor 通过 (`f0c6ec1e26ea`) · PyTorch 通过 (`05a6f19baeca`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/http_guide/streaming_example.py)

<a id="task-20da4925ba18"></a>

## WebSocket 双向服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `websockets_example.py` | L1 通过 | Jittor 通过 (`73b532777ef9`) · PyTorch 通过 (`02d207b70560`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/http_guide/websockets_example.py)

<a id="task-1e30dd945e2e"></a>

## gRPC 服务接入

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `grpc_guide.py` | L1 通过 | Jittor 通过 (`e9dc100ccf3d`) · PyTorch 通过 (`f9f720c95886`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](workflows.md) · `examples/run_workflow.py protobuf`


[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/grpc_proxy)

<a id="task-f780e03546c2"></a>

## 多模型服务组合

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `chaining_example.py` | L1 通过 | Jittor 通过 (`1b6f170014e5`) · PyTorch 通过 (`7b9850ec9e32`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/model_composition)

<a id="task-29463e4de389"></a>

## 参数化服务应用构建

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `app_builder.py` | L1 通过 | Jittor 通过 (`f4d46401e617`) · PyTorch 通过 (`9fe52c853824`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/app_builder.py)

<a id="task-0fa7526b929d"></a>

## 服务部署配置与更新

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `model_deployment.py` | L1 通过 | Jittor 通过 (`090db81d9399`) · PyTorch 通过 (`f1d79c2dc65f`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/configure_serve_deployment)

<a id="task-c9287a09ecca"></a>

## 模型服务自动扩缩容

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `autoscale_model_comp_example.py` | L1 通过 | Jittor 通过 (`8d57fb41c48c`) · PyTorch 通过 (`9f3abc7a114f`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/autoscale_model_comp_example.py)

<a id="task-bf046db62fa8"></a>

## 自定义请求路由

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_request_router_app.py` | L1 通过 | Jittor 通过 (`df35bc097779`) · PyTorch 通过 (`b0336fdf1dc8`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/custom_request_router_app.py)

<a id="task-ad0d28d40395"></a>

## 服务过载保护

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `load_shedding.py` | L1 通过 | Jittor 通过 (`f43b31686590`) · PyTorch 通过 (`c86d1e0a1f1b`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/load_shedding.py)

<a id="task-a3e46eb209aa"></a>

## 请求并发与超时管理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `requests_best_practices.py` | L1 通过 | Jittor 通过 (`604b76840d81`) · PyTorch 通过 (`6b3f6d25c60d`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/requests_best_practices.py)

<a id="task-17d61160702f"></a>

## 服务故障恢复

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `sleepy_pid.py` | L1 通过 | Jittor 通过 (`97e5ba4f7d75`) · PyTorch 通过 (`bbb88b9cdc55`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](workflows.md) · `examples/run_workflow.py redeploy`


[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/fault_tolerance)

<a id="task-a4305125dd32"></a>

## 服务日志与指标监控

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_metric_snippet.py` | L1 通过 | Jittor 通过 (`4e35d33638a6`) · PyTorch 通过 (`184d066f359f`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/monitoring)

<a id="task-174bff2acf45"></a>

## 部署依赖隔离

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `varying_deps.py` | L1 通过 | Jittor 通过 (`3b9085f35ee2`) · PyTorch 通过 (`3b00df350178`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/varying_deps.py)

<a id="task-039bbc9f919e"></a>

## 文本分类生产部署

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `text_ml.py` | L1 通过 | Jittor 通过 (`abe94ce4557b`) · PyTorch 通过 (`1b27a86ca077`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `text_ml.py` | L1 通过 | Jittor 通过 (`6fd821ca7cca`) · PyTorch 通过 (`44535c0487f9`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](workflows.md) · `examples/run_workflow.py summarize`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/production_guide/text_ml.py)

<a id="task-26ecfe79692e"></a>

## Ray Client 远程调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `run_tune.py` | L1 失败 | Jittor 失败 (`665125871f93`) · PyTorch 失败 (`b484484f1ec8`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/util/client/examples/run_tune.py)

<a id="task-5d51496fd1c1"></a>

## 强化学习训练指标采集

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_metrics_in_algorithm_training_step.py`<br>L2/L3 · `92efde5b` · VPG · 10 回合 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`df98df89dfeb`) · PyTorch 通过 (`09e48f596fec`)<br>FP32 · 1.19e-07 / 1.19e-07 / 9.54e-07 · 所选路径不含恢复 · `6e4ae2a24bf9` · [运行当前配置](training.md) · `custom_metrics_in_algorithm_training_step`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `custom_metrics_in_algorithm_training_step.py`<br>L2/L3 · `92efde5b` · VPG · 10 回合 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`87c08b407adf`) · PyTorch 通过 (`46c5d2aa9823`)<br>FP32 · 9.54e-07 / 1.19e-07 / 2.38e-07 · 所选路径不含恢复 · `2593ca2f81a2` · [运行当前配置](training.md) · `custom_metrics_in_algorithm_training_step`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/metrics)

<a id="task-afc1fb2bfc9b"></a>

## 策略检查点保存与恢复

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `checkpoint_by_custom_criteria.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，三轮迭代，恢复次数 1 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2 通过，L3 超差<br>FP64 L2/L3 通过 | Jittor 通过 (`dfaf847b72af`) · PyTorch 通过 (`6f5bdd7064fa`)<br>FP32 · 2.02e-05 / 2.02e-05 / 2.02e-05 · 仅恢复模型权重 · `de1139e9648f` · [运行当前配置](training.md) · `checkpoint_by_custom_criteria` · 第 1 步 `updated/encoder.actor_encoder.net.mlp.2.weight`<br>FP64 · 4.27e-15 / 5e-11 / 4.28e-15 · 按 Ray 的 FP32 转换恢复权重 · `adf4cc8b1f7e` · [运行当前配置](training.md) · `checkpoint_by_custom_criteria` · 恢复最大绝对差 2.81e-08<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/checkpoints/continue_training_from_checkpoint.py)

<a id="task-a180813c0424"></a>

## 策略模型导出

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `onnx_torch_lstm.py` | L1 失败 | Jittor 失败 (`69ddd018a97f`) · PyTorch 失败 (`8f5de9be7e1d`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/checkpoints/cartpole_dqn_export.py)

<a id="task-6e3704a828fc"></a>

## 自定义 Gym 环境

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_gym_env.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`c5b5abdbb272`) · PyTorch 通过 (`61c2272bbe8a`)<br>FP32 · 2.98e-07 / 2.83e-07 / 2.38e-07 · 所选路径不含恢复 · `cc06b84edb9b` · [运行当前配置](training.md) · `custom_gym_env`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `custom_gym_env.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`ddc3af96d069`) · PyTorch 通过 (`4f9af2f6c02e`)<br>FP32 · 1.66e-07 / 3.07e-07 / 3.56e-07 · 所选路径不含恢复 · `22d05ee44c55` · [运行当前配置](training.md) · `custom_gym_env`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/custom_gym_env.py)

<a id="task-7929d77180bd"></a>

## 环境渲染与录像

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `env_rendering_and_recording.py`<br>L2/L3 · `92efde5b` · PPO · 128 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32（原始批次） L2/L3 通过<br>FP64（原始批次） L2/L3 通过<br>FP32（固定环境种子） L2 通过，L3 超差<br>FP64（固定环境种子） L2/L3 通过 | Jittor 通过 (`7a2e94bf6f49`) · PyTorch 通过 (`5525594040ec`)<br>FP32（原始批次） · 9.54e-07 / 2.38e-07 / 9.54e-07 · 所选路径不含恢复 · `ecfd53f8790e` · [运行当前配置](training.md) · `env_rendering_and_recording`<br>FP64（原始批次） · 1.78e-15 / 5e-16 / 3.39e-09 · 所选路径不含恢复 · `ef9cc948429c` · [运行当前配置](training.md) · `env_rendering_and_recording`<br>FP32（固定环境种子） · 1.25e-06 / 1.25e-06 / 1.25e-06 · 所选路径不含恢复 · `963460ac7ae9` · [运行当前配置](training.md) · `env_rendering_and_recording` · 第 1 步 `updated/encoder.actor_encoder.net.mlp.2.weight`<br>FP64（固定环境种子） · 1.36e-14 / 1.36e-14 / 9.48e-10 · 所选路径不含恢复 · `eef501b176c4` · [运行当前配置](training.md) · `env_rendering_and_recording`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `env_rendering_and_recording.py`<br>L2/L3 · `92efde5b` · PPO · 128 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32（原始批次） L2 通过，L3 超差<br>FP64（原始批次） L2/L3 通过<br>FP32（固定环境种子） L2 通过，L3 超差<br>FP64（固定环境种子） L2/L3 通过 | Jittor 通过 (`d036b73732ae`) · PyTorch 通过 (`73cf292d2eea`)<br>FP32（原始批次） · 2.14e-06 / 2.16e-06 / 2.16e-06 · 所选路径不含恢复 · `dd1a2f6aac45` · [运行当前配置](training.md) · `env_rendering_and_recording` · 第 1 步 `updated/encoder.actor_encoder.net.mlp.0.weight`<br>FP64（原始批次） · 1.3e-15 / 1.31e-15 / 4.37e-09 · 所选路径不含恢复 · `f6e69c839a4c` · [运行当前配置](training.md) · `env_rendering_and_recording`<br>FP32（固定环境种子） · 1.65e-06 / 1.65e-06 / 1.65e-06 · 所选路径不含恢复 · `069cf55b9dca` · [运行当前配置](training.md) · `env_rendering_and_recording` · 第 1 步 `updated/encoder.actor_encoder.net.mlp.2.weight`<br>FP64（固定环境种子） · 7.15e-15 / 7.15e-15 / 9.48e-10 · 所选路径不含恢复 · `b969a1750091` · [运行当前配置](training.md) · `env_rendering_and_recording`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/env_rendering_and_recording.py)

<a id="task-620d973022ef"></a>

## 异步环境向量化

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `async_gym_env_vectorization.py`<br>L2/L3 · `92efde5b` · PPO · 128 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`02454b6613ce`) · PyTorch 通过 (`ec20275ed7db`)<br>FP32 · 9.54e-07 / 2.53e-07 / 9.54e-07 · 所选路径不含恢复 · `0c3c658ae851` · [运行当前配置](training.md) · `async_gym_env_vectorization`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `async_gym_env_vectorization.py`<br>L2/L3 · `92efde5b` · PPO · 128 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`9a3b816714cf`) · PyTorch 通过 (`2e6e075a5c60`)<br>FP32 · 5.96e-08 / 1.19e-07 / 6.01e-08 · 所选路径不含恢复 · `93541762cba1` · [运行当前配置](training.md) · `async_gym_env_vectorization`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/async_gym_env_vectorization.py)

<a id="task-7a6b4ae8d0c5"></a>

## 多智能体环境动作调度

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `agents_act_in_sequence.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`5b9400c5da9e`) · PyTorch 通过 (`6ffcb1f03061`)<br>FP32 · 4.77e-07 / 9.54e-07 / 9.54e-07 · 所选路径不含恢复 · `0d7ba3f01187` · [运行当前配置](training.md) · `agents_act_in_sequence`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `agents_act_in_sequence.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`f254aa4a130a`) · PyTorch 通过 (`910da7acad47`)<br>FP32 · 1.91e-06 / 9.54e-07 / 9.54e-07 · 所选路径不含恢复 · `5a0a6166997d` · [运行当前配置](training.md) · `agents_act_in_sequence`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/agents_act_in_sequence.py)

<a id="task-5cbd1b407e2d"></a>

## Protobuf 观测空间

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `env_w_protobuf_observations.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`3ca4abb9a996`) · PyTorch 通过 (`f2d6aa0e6933`)<br>FP32 · 9.54e-07 / 9.54e-07 / 9.54e-07 · 所选路径不含恢复 · `559ffe65b66a` · [运行当前配置](training.md) · `env_w_protobuf_observations`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `env_w_protobuf_observations.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`948dedcbbc5b`) · PyTorch 通过 (`038360ab4da0`)<br>FP32 · 9.54e-07 / 9.54e-07 / 1.19e-07 · 所选路径不含恢复 · `d4067792e1ab` · [运行当前配置](training.md) · `env_w_protobuf_observations`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/env_w_protobuf_observations.py)

<a id="task-1e596e93c0cb"></a>

## 外部环境 TCP 接入

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `env_connecting_to_rllib_w_tcp_client.py` | L1 证据不足 | Jittor 证据不足 (`39cbebe25235`) · PyTorch 证据不足 (`3e73756b6107`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `env_connecting_to_rllib_w_tcp_client.py` | L1 证据不足 | Jittor 证据不足 (`03bf7776400c`) · PyTorch 证据不足 (`1e9f34b17670`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/env_connecting_to_rllib_w_tcp_client.py)

<a id="task-7716848d945d"></a>

## Unity3D 仿真接入

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `unity3d_env_local.py` | L1 前置阻塞 | Jittor 前置阻塞 (`6409a1e91015`) · PyTorch 前置阻塞 (`013a502d83f6`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/unity3d_env_local.py)

<a id="task-3c3e5ca4c072"></a>

## 多臂老虎机推荐环境

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `bandit_envs_recommender_system.py` | L1 通过 | Jittor 通过 (`a378356338f2`) · PyTorch 通过 (`3ec28178856c`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/classes/multi_agent/bandit_envs_recommender_system.py)

<a id="task-d873f1bc23de"></a>

## 自定义策略网络

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_lstm_rl_module.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32（原始批次） L2 通过，L3 超差<br>FP64（原始批次） L2/L3 通过<br>FP32（固定环境种子） L2/L3 通过<br>FP64（固定环境种子） L2/L3 通过 | Jittor 通过 (`9bca3e660e05`) · PyTorch 通过 (`ebe27e7063b7`)<br>FP32（原始批次） · 1.55e-06 / 1.56e-06 / 1.56e-06 · 所选路径不含恢复 · `9634e6544d19` · [运行当前配置](training.md) · `custom_lstm_rl_module` · 第 1 步 `updated/_fc_net.0.weight`<br>FP64（原始批次） · 2.16e-15 / 2.19e-15 / 2.2e-15 · 所选路径不含恢复 · `166ccc90a079` · [运行当前配置](training.md) · `custom_lstm_rl_module`<br>FP32（固定环境种子） · 9.54e-07 / 5.03e-07 / 5.03e-07 · 所选路径不含恢复 · `8986ba788d82` · [运行当前配置](training.md) · `custom_lstm_rl_module`<br>FP64（固定环境种子） · 1.78e-15 / 6.18e-16 / 6.42e-16 · 所选路径不含恢复 · `aeb6472ed48b` · [运行当前配置](training.md) · `custom_lstm_rl_module`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `custom_lstm_rl_module.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2 通过，L3 超差<br>FP64 L2/L3 通过 | Jittor 通过 (`a1b87dbd6bc9`) · PyTorch 通过 (`b3ad159ca1ce`)<br>FP32 · 1.76e-06 / 1.76e-06 / 1.76e-06 · 所选路径不含恢复 · `fa9611cd2413` · [运行当前配置](training.md) · `custom_lstm_rl_module` · 第 1 步 `updated/_fc_net.0.weight`<br>FP64 · 3.3e-15 / 3.31e-15 / 3.31e-15 · 所选路径不含恢复 · `364f8d8b6327` · [运行当前配置](training.md) · `custom_lstm_rl_module`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/custom_cnn_rl_module.py)

<a id="task-1a8692e0bc24"></a>

## 策略动作掩码

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `action_masking_rl_module.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 通过<br>FP32 L2/L3 通过 | Jittor 失败 (`e523fc2947fe`) · PyTorch 通过 (`e57f8704b271`)<br>Jittor 通过 (`f2e190da6653`) · PyTorch 通过 (`1fa1b3c901ed`)<br>Jittor 失败 (`c6afa07fdfc1`) · PyTorch 通过 (`bed537d53983`)<br>Jittor 通过 (`b6a499096503`) · PyTorch 通过 (`db8bf3fd5c58`)<br>FP32 · 4.77e-07 / 4.77e-07 / 4.77e-07 · 所选路径不含恢复 · `1fdba3b4283f` · [运行当前配置](training.md) · `action_masking_rl_module`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `action_masking_rl_module.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 通过<br>FP32 L2/L3 通过 | Jittor 失败 (`70c2b947084e`) · PyTorch 通过 (`cdcd8fcd811d`)<br>Jittor 通过 (`ed4235f3f083`) · PyTorch 通过 (`e13547465941`)<br>Jittor 失败 (`622284f9b3c5`) · PyTorch 通过 (`c5d2356a6c39`)<br>Jittor 通过 (`84b6e755df63`) · PyTorch 通过 (`e949eb01934d`)<br>FP32 · 4.77e-07 / 4.77e-07 / 4.77e-07 · 所选路径不含恢复 · `4066d62ea60a` · [运行当前配置](training.md) · `action_masking_rl_module`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](rllib-config.md#activations) · `action_masking_rl_module.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/action_masking_rl_module.py)

<a id="task-42257cdb709f"></a>

## 策略模块新接口迁移

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `migrate_modelv2_to_new_api_stack_by_config.py`<br>`92efde5b` · 策略迁移，回报阈值 350<br>`5683a577` · 策略迁移，回报阈值 350<br>`2f78cfaa` · 策略迁移，回报阈值 350<br>`c4d276d9` · 策略迁移，回报阈值 350<br>L2/L3 · `c4d276d9` · PPO · 64 环境步，三轮迭代，ModelV2 循环状态 · 1 个进程 · AMD EPYC 7763 64-Core Processor | 基线 L1 失败<br>锁定版 92efde5b 策略迁移 失败<br>5683a577 策略迁移 失败<br>2f78cfaa 策略迁移 失败<br>c4d276d9 策略迁移 通过<br>FP32（原生默认） L2 通过，L3 超差<br>FP32（原生关闭 oneDNN） L2/L3 通过 | Jittor 失败 (`9482ef856d99`) · PyTorch 通过 (`08ea24a78083`)<br>Jittor 失败 (`ae03408dd5fb`) · PyTorch 通过 (`0d7873f1edb0`)<br>Jittor 失败 (`efc5c71b333e`) · PyTorch 通过 (`32d5bbade7d1`)<br>Jittor 失败 (`db25d1512c13`) · PyTorch 通过 (`f437ccb86875`)<br>Jittor 通过 (`3a9e031efb8f`) · PyTorch 通过 (`a81e8a3b2310`)<br>FP32（原生默认） · 1.29e-06 / 1.31e-06 / 1.31e-06 · 所选路径不含恢复 · `2ad5d899d9e2` · [运行当前配置](training.md) · `migrate_modelv2_to_new_api_stack_by_config` · 第 1 步 `updated/_model_v2.lstm.weight_ih_l0`<br>FP32（原生关闭 oneDNN） · 9.59e-07 / 9.72e-07 / 9.72e-07 · 所选路径不含恢复 · `e112187b1b6a` · [运行当前配置](training.md) · `migrate_modelv2_to_new_api_stack_by_config`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/migrate_modelv2_to_new_api_stack_by_config.py)

<a id="task-abbfad5799f4"></a>

## 策略预训练与多智能体迁移

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pretraining_single_agent_training_multi_agent.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，单策略权重迁移到双策略训练 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`89cb95a30a7f`) · PyTorch 通过 (`df1617aee951`)<br>FP32 · 9.54e-07 / 9.54e-07 / 9.54e-07 · 仅恢复模型权重 · `22125ed2c8be` · [运行当前配置](training.md) · `pretraining_single_agent_training_multi_agent`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/pretraining_single_agent_training_multi_agent.py)

<a id="task-4acc5348affb"></a>

## 自定义观测预处理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `single_agent_observation_preprocessor.py`<br>`92efde5b` · 代表配置<br>`90c501d0` · 代表配置<br>`2f78cfaa` · 代表配置<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | 基线 L1 失败<br>锁定版 92efde5b 代表配置 通过<br>90c501d0 代表配置 通过<br>2f78cfaa 代表配置 失败<br>FP32（原始批次） L2/L3 通过<br>FP32（重新采样） L2 通过，L3 超差<br>FP32（固定环境种子） L2/L3 通过 | Jittor 失败 (`f8b9b9f7887c`) · PyTorch 通过 (`313feb7fcdda`)<br>Jittor 通过 (`67b5fdebabdf`) · PyTorch 通过 (`e20c7aa4ac5a`)<br>Jittor 通过 (`fc1d9574054e`) · PyTorch 通过 (`6d3f9fa228cf`)<br>Jittor 失败 (`3a6be50d3546`) · PyTorch 通过 (`ddd77d5ab75c`)<br>FP32（原始批次） · 1.48e-06 / 1.48e-06 / 1.48e-06 · 所选路径不含恢复 · `4ec68636fe8a` · [运行当前配置](training.md) · `single_agent_observation_preprocessor`<br>FP32（重新采样） · 2.45e-06 / 2.45e-06 / 2.45e-06 · 所选路径不含恢复 · `c98faffe94f9` · [运行当前配置](training.md) · `single_agent_observation_preprocessor` · 第 1 步 `updated/encoder.encoder.tokenizer.net.mlp.2.weight`<br>FP32（固定环境种子） · 9.54e-07 / 6.23e-07 / 6.24e-07 · 所选路径不含恢复 · `f21d42ff5c09` · [运行当前配置](training.md) · `single_agent_observation_preprocessor`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `single_agent_observation_preprocessor.py`<br>`92efde5b` · 代表配置<br>`90c501d0` · 代表配置<br>`2f78cfaa` · 代表配置<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | 基线 L1 失败<br>锁定版 92efde5b 代表配置 通过<br>90c501d0 代表配置 通过<br>2f78cfaa 代表配置 失败<br>FP32 L2/L3 通过 | Jittor 失败 (`4b144e480c4f`) · PyTorch 通过 (`74b2327c6992`)<br>Jittor 通过 (`de2c42d32140`) · PyTorch 通过 (`d4cb8f1a35df`)<br>Jittor 通过 (`4a45163c9eaf`) · PyTorch 通过 (`115ab7790113`)<br>Jittor 失败 (`8512003a2957`) · PyTorch 通过 (`1698623b231a`)<br>FP32 · 7.15e-07 / 7.15e-07 / 7.15e-07 · 所选路径不含恢复 · `3b7946b79372` · [运行当前配置](training.md) · `single_agent_observation_preprocessor`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/single_agent_observation_preprocessor.py)

<a id="task-ac76fdc4b5cb"></a>

## 字典观测展平

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `flatten_observations_dict_space.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`0048618998a9`) · PyTorch 通过 (`eed3416285e4`)<br>FP32 · 1.19e-07 / 1.19e-07 / 1.19e-07 · 所选路径不含恢复 · `7df91c704b2a` · [运行当前配置](training.md) · `flatten_observations_dict_space`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `flatten_observations_dict_space.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`2d211df7eaea`) · PyTorch 通过 (`13fb76247680`)<br>FP32 · 5.96e-08 / 5.96e-08 / 9.54e-07 · 所选路径不含恢复 · `da42f6bd42a8` · [运行当前配置](training.md) · `flatten_observations_dict_space`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/flatten_observations_dict_space.py)

<a id="task-dc308a3b7848"></a>

## 观测帧堆叠

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `frame_stacking.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 通过<br>FP32 L2/L3 通过 | Jittor 失败 (`0d8d3d14b879`) · PyTorch 通过 (`a83c740b9731`)<br>Jittor 通过 (`25a383f4b67b`) · PyTorch 通过 (`6c8bfaf308d7`)<br>Jittor 失败 (`7aec72b443b9`) · PyTorch 通过 (`9388b645316c`)<br>Jittor 通过 (`76d305fac5ce`) · PyTorch 通过 (`9df162b845fb`)<br>FP32 · 7.1e-07 / 7.1e-07 / 7.1e-07 · 所选路径不含恢复 · `c5b782c0755e` · [运行当前配置](training.md) · `frame_stacking`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `frame_stacking.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 通过<br>FP32 L2/L3 通过 | Jittor 失败 (`d18d36507f04`) · PyTorch 通过 (`785515d9d6ff`)<br>Jittor 通过 (`ecad70c46331`) · PyTorch 通过 (`dc6b49b64232`)<br>Jittor 失败 (`5b78366e230e`) · PyTorch 通过 (`ac09aa035edd`)<br>Jittor 通过 (`b932f90a85d2`) · PyTorch 通过 (`805f151f2fc9`)<br>FP32 · 4.08e-07 / 4.19e-07 / 4.23e-07 · 所选路径不含恢复 · `2bf2fa4fedaf` · [运行当前配置](training.md) · `frame_stacking`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](rllib-config.md#activations) · `frame_stacking.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/frame_stacking.py)

<a id="task-3841760fff69"></a>

## 观测均值方差归一化

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `mean_std_filtering.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 通过<br>FP32 L2/L3 通过 | Jittor 失败 (`c5f66332a56e`) · PyTorch 通过 (`5af8877e41f9`)<br>Jittor 通过 (`9c60b0b1db1c`) · PyTorch 通过 (`a9110a312c63`)<br>Jittor 失败 (`f1ea6f926eea`) · PyTorch 通过 (`1fabd4dc266e`)<br>Jittor 通过 (`238a71c14fc5`) · PyTorch 通过 (`1879efac3af0`)<br>FP32 · 1.42e-06 / 1.42e-06 / 1.42e-06 · 所选路径不含恢复 · `eb8bf69bdac2` · [运行当前配置](training.md) · `mean_std_filtering`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `mean_std_filtering.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 通过<br>FP32 L2/L3 通过 | Jittor 失败 (`3dfd73a47dec`) · PyTorch 通过 (`cf1fefcff2d5`)<br>Jittor 通过 (`57e87ee14cc4`) · PyTorch 通过 (`03cace0344dc`)<br>Jittor 失败 (`98af2102050d`) · PyTorch 通过 (`d666d2bab8e6`)<br>Jittor 通过 (`c6a9e6750850`) · PyTorch 通过 (`7f0268c1ab12`)<br>FP32 · 2.31e-07 / 2.53e-07 / 2.61e-07 · 所选路径不含恢复 · `9b719a2e6c45` · [运行当前配置](training.md) · `mean_std_filtering`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](rllib-config.md#activations) · `mean_std_filtering.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/mean_std_filtering.py)

<a id="task-b736c79bfa12"></a>

## 历史动作与奖励连接

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `prev_actions_prev_rewards.py`<br>`92efde5b` · 代表配置<br>`90c501d0` · 代表配置<br>`2f78cfaa` · 代表配置<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | 基线 L1 失败<br>锁定版 92efde5b 代表配置 通过<br>90c501d0 代表配置 通过<br>2f78cfaa 代表配置 失败<br>FP32 L2/L3 通过 | Jittor 失败 (`2feddcdb8121`) · PyTorch 通过 (`2e7f4f79b779`)<br>Jittor 通过 (`a9cf497b50af`) · PyTorch 通过 (`6981b4fb600d`)<br>Jittor 通过 (`dfb349ec0d79`) · PyTorch 通过 (`a055b34f7c57`)<br>Jittor 失败 (`1a93b78573a1`) · PyTorch 通过 (`4beafedae740`)<br>FP32 · 9.54e-07 / 9.54e-07 / 9.54e-07 · 所选路径不含恢复 · `36bd68218491` · [运行当前配置](training.md) · `prev_actions_prev_rewards`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `prev_actions_prev_rewards.py`<br>`92efde5b` · 代表配置<br>`90c501d0` · 代表配置<br>`2f78cfaa` · 代表配置<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | 基线 L1 失败<br>锁定版 92efde5b 代表配置 通过<br>90c501d0 代表配置 通过<br>2f78cfaa 代表配置 失败<br>FP32 L2/L3 通过 | Jittor 失败 (`37a6ada63c2f`) · PyTorch 通过 (`7f6249cc4ee1`)<br>Jittor 通过 (`f483669ca478`) · PyTorch 通过 (`b74eed4bab7c`)<br>Jittor 通过 (`2add00e92877`) · PyTorch 通过 (`2dd8331259f0`)<br>Jittor 失败 (`21bb903667ee`) · PyTorch 通过 (`7a4214a9c140`)<br>FP32 · 1.64e-07 / 1.64e-07 / 1.64e-07 · 所选路径不含恢复 · `a3702e0e9c17` · [运行当前配置](training.md) · `prev_actions_prev_rewards`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/prev_actions_prev_rewards.py)

<a id="task-b103b2b57d27"></a>

## 自定义策略评估

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_evaluation.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，三轮迭代，2 个评估进程 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`e17a764c4138`) · PyTorch 通过 (`71259dc2f69d`)<br>FP32 · 3.82e-07 / 4.38e-07 / 4.54e-07 · 所选路径不含恢复 · `4ce89b830df7` · [运行当前配置](training.md) · `custom_evaluation`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `custom_evaluation.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，三轮迭代，2 个评估进程 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`bc8a43008021`) · PyTorch 通过 (`a1c96d970cd4`)<br>FP32 · 4.01e-07 / 4.54e-07 / 4.65e-07 · 所选路径不含恢复 · `92756010250c` · [运行当前配置](training.md) · `custom_evaluation`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/evaluation/custom_evaluation.py)

<a id="task-7ea2466117c4"></a>

## 训练并行策略评估

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `evaluation_parallel_to_training.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，三轮迭代，2 个评估进程，每轮评估 4 回合 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`421a7289424d`) · PyTorch 通过 (`b03d803d90cb`)<br>FP32 · 9.54e-07 / 9.54e-07 / 2.38e-07 · 所选路径不含恢复 · `85183eb988b1` · [运行当前配置](training.md) · `evaluation_parallel_to_training`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `evaluation_parallel_to_training.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，三轮迭代，2 个评估进程，每轮评估 4–9 回合 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`11b640e18f34`) · PyTorch 通过 (`bbe72cc40888`)<br>FP32 · 2.34e-07 / 5.31e-07 / 6.12e-07 · 所选路径不含恢复 · `f0a601300ef8` · [运行当前配置](training.md) · `evaluation_parallel_to_training`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/evaluation/evaluation_parallel_to_training.py)

<a id="task-626eb7bffacd"></a>

## 确定性采样与训练调试

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `deterministic_sampling_and_training.py` | L1 失败 | Jittor 失败 (`a0da276fe3ca`) · PyTorch 通过 (`b1fdb6fc4141`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `deterministic_sampling_and_training.py` | L1 通过 | Jittor 通过 (`83a2bdbc174b`) · PyTorch 通过 (`ccbd478faec8`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/debugging)

<a id="task-2ee1b30e6bfd"></a>

## PPO 策略模块加载

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ppo_load_rl_modules.py` | L1 失败 | Jittor 失败 (`41a7886f15ce`) · PyTorch 失败 (`c6a7e8c8f6d5`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/ppo_load_rl_modules.py)

<a id="task-fc40a931c29b"></a>

## PPO 自定义损失

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ppo_with_custom_loss_fn.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，三轮迭代 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2 通过，L3 超差<br>FP64 L2/L3 通过 | Jittor 通过 (`a49b7ad6d68a`) · PyTorch 通过 (`f5173a94e400`)<br>FP32 · 6.05e-05 / 6.05e-05 / 6.05e-05 · 所选路径不含恢复 · `5979b7ec2c17` · [运行当前配置](training.md) · `ppo_with_custom_loss_fn` · 第 1 步 `updated/encoder.encoder.net.mlp.2.weight`<br>FP64 · 3.57e-14 / 8.96e-09 / 9.81e-09 · 所选路径不含恢复 · `99bed15643af` · [运行当前配置](training.md) · `ppo_with_custom_loss_fn`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `ppo_with_custom_loss_fn.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，三轮迭代 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2 通过，L3 超差<br>FP64 L2/L3 通过 | Jittor 通过 (`e697979c2ece`) · PyTorch 通过 (`74847078c8ba`)<br>FP32 · 6.13e-05 / 6.13e-05 / 6.15e-05 · 所选路径不含恢复 · `161df23dbdb2` · [运行当前配置](training.md) · `ppo_with_custom_loss_fn` · 第 1 步 `updated/encoder.encoder.net.mlp.2.weight`<br>FP64 · 1.44e-13 / 8.5e-09 / 1.02e-08 · 所选路径不含恢复 · `eac972297278` · [运行当前配置](training.md) · `ppo_with_custom_loss_fn`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/ppo_with_custom_loss_fn.py)

<a id="task-fa097118776f"></a>

## PPO 学习率调度

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ppo_with_torch_lr_schedulers.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，三轮迭代 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`e8bdebd58831`) · PyTorch 通过 (`2bc0cf6a70cd`)<br>FP32 · 1.19e-07 / 1.79e-07 / 9.54e-07 · 所选路径不含恢复 · `e0ad36f95d77` · [运行当前配置](training.md) · `ppo_with_torch_lr_schedulers`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `ppo_with_torch_lr_schedulers.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，三轮迭代 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`57acea7cc200`) · PyTorch 通过 (`ee2584956403`)<br>FP32 · 9.54e-07 / 2.38e-07 / 1.19e-07 · 所选路径不含恢复 · `3346a205eb89` · [运行当前配置](training.md) · `ppo_with_torch_lr_schedulers`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/ppo_with_torch_lr_schedulers.py)

<a id="task-a0029bde30a8"></a>

## 价值函数独立优化器

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `separate_vf_lr_and_optimizer.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，三轮迭代 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2 通过，L3 超差<br>FP64 L2/L3 通过 | Jittor 通过 (`d94482acf908`) · PyTorch 通过 (`c12740e77d4c`)<br>FP32 · 2.25e-06 / 2.25e-06 / 2.25e-06 · 所选路径不含恢复 · `7f1b68618a9d` · [运行当前配置](training.md) · `separate_vf_lr_and_optimizer` · 第 1 步 `updated/encoder.actor_encoder.net.mlp.2.weight`<br>FP64 · 4.27e-15 / 1.53e-09 / 8.08e-10 · 所选路径不含恢复 · `8c06d4ceb264` · [运行当前配置](training.md) · `separate_vf_lr_and_optimizer`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `separate_vf_lr_and_optimizer.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，三轮迭代 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2 通过，L3 超差<br>FP64 L2/L3 通过 | Jittor 通过 (`3ed1cff89069`) · PyTorch 通过 (`d04dbd606e51`)<br>FP32 · 1.51e-06 / 1.53e-06 / 1.53e-06 · 所选路径不含恢复 · `613b2354b690` · [运行当前配置](training.md) · `separate_vf_lr_and_optimizer` · 第 1 步 `updated/encoder.actor_encoder.net.mlp.2.weight`<br>FP64 · 1.89e-15 / 1.66e-09 / 1.01e-10 · 所选路径不含恢复 · `4ff9966e2678` · [运行当前配置](training.md) · `separate_vf_lr_and_optimizer`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/separate_vf_lr_and_optimizer.py)

<a id="task-5fa0b5516a54"></a>

## 自回归动作建模

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `autoregressive_actions.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`3ccccd0578e7`) · PyTorch 通过 (`246e9c655f9b`)<br>FP32 · 1.43e-06 / 7.15e-07 / 4.77e-07 · 所选路径不含恢复 · `afbe123b32bf` · [运行当前配置](training.md) · `autoregressive_actions`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `autoregressive_actions.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`cb1a8ba4d188`) · PyTorch 通过 (`7a163e0d4e6a`)<br>FP32 · 4.77e-07 / 4.77e-07 / 2.38e-07 · 所选路径不含恢复 · `5aa241131165` · [运行当前配置](training.md) · `autoregressive_actions`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/actions/autoregressive_actions.py)

<a id="task-6b9af67aefa6"></a>

## 自定义动作分布

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_action_distribution.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`dbcb6b0d466e`) · PyTorch 通过 (`e2cf0584c745`)<br>FP32 · 1.19e-07 / 9.54e-07 / 1.19e-07 · 所选路径不含恢复 · `2174a903678b` · [运行当前配置](training.md) · `custom_action_distribution`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `custom_action_distribution.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`a861e0957550`) · PyTorch 通过 (`e77113ad35ca`)<br>FP32 · 9.54e-07 / 5.96e-08 / 9.54e-07 · 所选路径不含恢复 · `4d2c2fbfc811` · [运行当前配置](training.md) · `custom_action_distribution`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/actions/custom_action_distribution.py)

<a id="task-edd70a936078"></a>

## 嵌套动作空间

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `nested_action_spaces.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`edf93d71a488`) · PyTorch 通过 (`36da85eb6776`)<br>FP32 · 9.54e-07 / 1.91e-06 / 3.81e-06 · 所选路径不含恢复 · `2a3e55c78860` · [运行当前配置](training.md) · `nested_action_spaces`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `nested_action_spaces.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`f7ff9a5dbb96`) · PyTorch 通过 (`b256c9174522`)<br>FP32 · 9.54e-07 / 1.91e-06 / 1.91e-06 · 所选路径不含恢复 · `28767c03a145` · [运行当前配置](training.md) · `nested_action_spaces`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/actions/nested_action_spaces.py)

<a id="task-0aa74d037665"></a>

## 多智能体协同训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `multi_agent_cartpole.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`4b6f0e99abea`) · PyTorch 通过 (`cecc58d611d1`)<br>FP32 · 9.54e-07 / 2.09e-07 / 9.54e-07 · 所选路径不含恢复 · `63d798356dab` · [运行当前配置](training.md) · `multi_agent_cartpole`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `multi_agent_cartpole.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`c9545e3fa836`) · PyTorch 通过 (`6a79652c64a8`)<br>FP32 · 9.54e-07 / 5.96e-08 / 1.19e-07 · 所选路径不含恢复 · `d0529d89840f` · [运行当前配置](training.md) · `multi_agent_cartpole`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/multi_agent_cartpole.py)

<a id="task-420019f9182d"></a>

## 启发式与学习策略混合

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_heuristic_policy.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`09728e0bc551`) · PyTorch 通过 (`111f71a77a21`)<br>FP32 · 9.54e-07 / 9.54e-07 / 9.54e-07 · 所选路径不含恢复 · `cd3afe7d43f6` · [运行当前配置](training.md) · `custom_heuristic_policy`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `custom_heuristic_policy.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`74ee4c6ab1fc`) · PyTorch 通过 (`8cb26b844762`)<br>FP32 · 9.54e-07 / 9.54e-07 / 9.54e-07 · 所选路径不含恢复 · `586aa5696720` · [运行当前配置](training.md) · `custom_heuristic_policy`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/custom_heuristic_policy.py)

<a id="task-9779124ddd45"></a>

## PettingZoo 独立策略训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pettingzoo_independent_learning.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`195be0543628`) · PyTorch 通过 (`c40b5ba652d4`)<br>FP32 · 9.54e-07 / 1.91e-06 / 4.77e-07 · 所选路径不含恢复 · `a9a5b1dc29b5` · [运行当前配置](training.md) · `pettingzoo_independent_learning`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `pettingzoo_independent_learning.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`3de6073dc649`) · PyTorch 通过 (`c5343ef4d866`)<br>FP32 · 4.77e-07 / 4.77e-07 / 9.54e-07 · 所选路径不含恢复 · `7244d3766e3d` · [运行当前配置](training.md) · `pettingzoo_independent_learning`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/pettingzoo_independent_learning.py)

<a id="task-e81c19352e75"></a>

## PettingZoo 参数共享训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pettingzoo_parameter_sharing.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`1214bad2dba1`) · PyTorch 通过 (`d7c2c3e5e982`)<br>FP32 · 9.54e-07 / 9.54e-07 / 9.54e-07 · 所选路径不含恢复 · `3724f5f7b34b` · [运行当前配置](training.md) · `pettingzoo_parameter_sharing`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `pettingzoo_parameter_sharing.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`38852d75fcbf`) · PyTorch 通过 (`435d65460a07`)<br>FP32 · 4.77e-07 / 4.77e-07 / 9.54e-07 · 所选路径不含恢复 · `c056d71eb966` · [运行当前配置](training.md) · `pettingzoo_parameter_sharing`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/pettingzoo_parameter_sharing.py)

<a id="task-14543913c55c"></a>

## OpenSpiel 自博弈

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `self_play_with_open_spiel.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，OpenSpiel 随机对手，仅更新主策略 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`85db9ee7341f`) · PyTorch 通过 (`f974f4d2cb41`)<br>FP32 · 4.77e-07 / 2.38e-07 / 2.38e-07 · 所选路径不含恢复 · `227e5e118aaa` · [运行当前配置](training.md) · `self_play_with_open_spiel`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `self_play_with_open_spiel.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，OpenSpiel 随机对手，仅更新主策略 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`b5fb26ce2c19`) · PyTorch 通过 (`96b78c19b06b`)<br>FP32 · 2.38e-07 / 2.38e-07 / 2.38e-07 · 所选路径不含恢复 · `5ccae76d71de` · [运行当前配置](training.md) · `self_play_with_open_spiel`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/self_play_with_open_spiel.py)

<a id="task-d192ed346c2f"></a>

## 集中式 Critic 训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `centralized_critic.py`<br>L2/L3 · `92efde5b` · 集中式价值函数，2 条样本，第 3 步价值损失截断 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`3a3c4a9e61d8`) · PyTorch 通过 (`1e2ed9c936d1`)<br>FP32 · 2.09e-07 / 2.53e-07 / 4.77e-07 · 所选路径不含恢复 · `0528eb7cd108` · [运行当前配置](training.md) · `centralized_critic`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/centralized_critic.py)

<a id="task-54daa00d7612"></a>

## 经验回放缓冲区

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `replay_buffer_api.py` | L1 失败 | Jittor 失败 (`a1cbd4c66b15`) · PyTorch 失败 (`2b8ff67554b0`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/replay_buffer_api.py)

<a id="task-06f12d2691be"></a>

## 离线经验数据采集

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `cartpole_recording.py` | L1 通过 | Jittor 通过 (`b11fcf67536d`) · PyTorch 通过 (`878c97ef96e6`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/cartpole_recording.py)

<a id="task-295f8eecb4b0"></a>

## 自定义离线训练输入

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_input_api.py` | L1 失败 | Jittor 失败 (`0231eb7ceb02`) · PyTorch 失败 (`19c9b78205f2`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/custom_input_api.py)

<a id="task-e4f17d8f4722"></a>

## 离线强化学习

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `offline_rl.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU<br>L2/L3 · `92efde5b` · CQL，256 条固定转移，双 Q 网络与目标更新 · 1 个进程 · AMD EPYC 7763 64-Core Processor | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 通过<br>FP32 L2/L3 通过 | Jittor 失败 (`50d8a0d4e383`) · PyTorch 通过 (`cdcc1de1781b`)<br>Jittor 通过 (`26ff0666d347`) · PyTorch 通过 (`c7b17f872064`)<br>Jittor 失败 (`92a284633d5a`) · PyTorch 通过 (`d49b5d1cbc01`)<br>Jittor 通过 (`c4e0ae660f05`) · PyTorch 通过 (`c9b2d09ad244`)<br>FP32 · 3.46e-06 / 2.38e-06 / 1.57e-05 · 所选路径不含恢复 · `dda51c88b2e2` · [运行当前配置](training.md) · `offline_rl`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](rllib-config.md#activations) · `offline_rl.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/offline_rl.py)

<a id="task-70417023bb7c"></a>

## 行为克隆与 PPO 微调

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `train_w_bc_finetune_w_ppo.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`5683a577` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU<br>`c4d276d9` · 在 Torch 模型配置中显式选用 ReLU · PPO 微调前回报 ≥ 200，微调后 ≥ 250<br>L2/L3 · `92efde5b` · 行为克隆和 PPO 各三步，批量 64，恢复次数 1 · 1 个进程 · AMD EPYC 7763 64-Core Processor | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 失败<br>5683a577 显式激活层 失败<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 失败<br>c4d276d9 显式激活层 通过<br>FP32 L2 未通过，PPO 初始权重不同，L3 超差<br>FP64 L2/L3 通过 | Jittor 失败 (`37dca87e5fc9`) · PyTorch 通过 (`c18925375271`)<br>Jittor 失败 (`d7da0048e9ba`) · PyTorch 通过 (`83be78e5e02b`)<br>Jittor 失败 (`605ad5c29149`) · PyTorch 通过 (`20bb850f553f`)<br>Jittor 失败 (`591414a35acb`) · PyTorch 通过 (`c4452b000de6`)<br>Jittor 失败 (`9790feeda35c`) · PyTorch 通过 (`293b693aa17a`)<br>Jittor 通过 (`6ca9903c3f5f`) · PyTorch 通过 (`63835a0541d3`)<br>FP32 · 3.4e-06 / 3.4e-06 / 3.4e-06 · 仅恢复模型权重 · `68bda4d3b167` · [运行当前配置](training.md) · `train_w_bc_finetune_w_ppo` · 第 1 步 `updated/bc/_pi.net.mlp.0.weight` · PPO 初始参数中有 7/12 个张量不同<br>FP64 · 9.93e-15 / 9.93e-15 / 9.93e-15 · 按 Ray 的 FP32 转换恢复权重 · `874eb26b2cdb` · [运行当前配置](training.md) · `train_w_bc_finetune_w_ppo` · PPO 初始参数中有 0/12 个张量不同 · 恢复最大绝对差 2.87e-08<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](rllib-config.md#activations) · `train_w_bc_finetune_w_ppo.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/train_w_bc_finetune_w_ppo.py)

<a id="task-5c52a8fd6591"></a>

## 强化学习实验定制

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_experiment.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，三轮迭代，恢复次数 2 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2 通过，L3 超差<br>FP64 L2/L3 通过 | Jittor 通过 (`0dd1dbd813c3`) · PyTorch 通过 (`cc8421614763`)<br>FP32 · 4.65e-06 / 4.65e-06 / 7.23e-06 · 仅恢复模型权重 · `032880c26118` · [运行当前配置](training.md) · `custom_experiment` · 第 1 步 `updated/encoder.actor_encoder.net.mlp.2.weight`<br>FP64 · 5.36e-15 / 4e-10 / 1.04e-14 · 按 Ray 的 FP32 转换恢复权重 · `3ab4831b90cd` · [运行当前配置](training.md) · `custom_experiment` · 恢复最大绝对差 2.94e-08<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_tune/custom_experiment.py)

<a id="task-725e79737c9c"></a>

## 强化学习日志定制

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_logger.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，固定回报和策略损失日志 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`ba74acb7d7e6`) · PyTorch 通过 (`9409b77e3d75`)<br>FP32 · 2.35e-07 / 2.42e-07 / 2.46e-07 · 所选路径不含恢复 · `ccc78af1537a` · [运行当前配置](training.md) · `custom_logger`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_tune/custom_logger.py)

<a id="task-7dca7e3403b5"></a>

## 强化学习进度监控

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `custom_progress_reporter.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，三策略映射和报告列 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`eace01877528`) · PyTorch 通过 (`49569b6ccb25`)<br>FP32 · 9.54e-07 / 9.54e-07 / 9.54e-07 · 所选路径不含恢复 · `8c353786f8ff` · [运行当前配置](training.md) · `custom_progress_reporter`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_tune/custom_progress_reporter.py)

<a id="task-eda48d072fe8"></a>

## 策略混合精度训练与推理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `float16_training_and_inference.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，三轮迭代 · scale 1000 · atol 1e-3 · rtol 1e-2 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP16 L2/L3 超差 | Jittor 通过 (`19976f140920`) · PyTorch 通过 (`882d69b42bfa`)<br>FP16 · 0.0917 / 0.301 / 8.25 · 所选路径不含恢复 · `7ce59b8823b2` · 第 1 步 `scaled_grad/encoder.actor_encoder.net.mlp.0.bias` · 熵指标类型不同<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/gpus/float16_training_and_inference.py)

<a id="task-f39d6dd959e6"></a>

## 学习器 GPU 资源分配

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `fractional_gpus_per_learner.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，三轮迭代，Ray 分配 0.5 GPU · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2 通过，L3 超差<br>FP64 L2/L3 通过 | Jittor 通过 (`7320bd2b1e19`) · PyTorch 通过 (`74f817294ec4`)<br>FP32 · 2.07e-06 / 2.07e-06 / 2.07e-06 · 所选路径不含恢复 · `e91bd16b5154` · [运行当前配置](training.md) · `fractional_gpus_per_learner` · 第 1 步 `updated/encoder.actor_encoder.net.mlp.2.weight`<br>FP64 · 2.39e-15 / 1.44e-09 / 9.93e-10 · 所选路径不含恢复 · `1f569d3cb50d` · [运行当前配置](training.md) · `fractional_gpus_per_learner`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/gpus/fractional_gpus_per_learner.py)

<a id="task-a9365ee95fe5"></a>

## 环境采样器 GPU 分配

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `gpus_on_env_runners.py` | L1 通过 | Jittor 通过 (`c346732b3bc4`) · PyTorch 通过 (`6cfecf722335`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/gpus/gpus_on_env_runners.py)

<a id="task-a6a410ef61ee"></a>

## 环境故障恢复

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `crashing_and_stalling_env.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，三轮迭代，第 3 个环境步注入故障并重启一次 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`203d4fde8c43`) · PyTorch 通过 (`ac423e4887c6`)<br>FP32 · 1.79e-07 / 9.54e-07 / 1.91e-06 · 所选路径不含恢复 · `5aeeff7c32d4` · [运行当前配置](training.md) · `crashing_and_stalling_env`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `crashing_and_stalling_env.py`<br>L2/L3 · `92efde5b` · PPO · 64 环境步，三轮迭代，第 3 个环境步注入故障并重启一次 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`d1bada511d09`) · PyTorch 通过 (`46c340bbd434`)<br>FP32 · 9.54e-07 / 1.66e-07 / 9.54e-07 · 所选路径不含恢复 · `21b86ccaa315` · [运行当前配置](training.md) · `crashing_and_stalling_env`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/fault_tolerance)

<a id="task-a6abf5696aeb"></a>

## NCCL AllReduce 集合通信

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `nccl_allreduce_example.py` | L1 通过† | Jittor 通过 (`49f1d58cbe00`) · PyTorch 通过 (`d8d9bd8dd787`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/util/collective/examples/nccl_allreduce_example.py)

<a id="task-391af94c8653"></a>

## NCCL 点对点通信

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `nccl_p2p_example_multigpu.py` | L1 通过† | Jittor 通过 (`c1dd529bd3b2`) · PyTorch 通过 (`6f41c9dde6fc`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](workflows.md) · `examples/run_workflow.py nccl`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/util/collective/examples/nccl_p2p_example_multigpu.py)

<a id="task-abee7eb5219c"></a>

## 强化学习策略服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `ray_serve_with_rllib.py` | L1 通过 | Jittor 通过 (`d56f9d217f85`) · PyTorch 通过 (`80c83a06dee8`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](workflows.md) · `examples/run_workflow.py policy`


[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_serve)

<a id="task-0788cd878e68"></a>

## 图神经网络分布式训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `distributed_sage_example.py` | L1 失败 | Jittor 失败 (`ec20bd2bb0da`) · PyTorch 通过 (`1263610c8de9`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch_geometric)

<a id="task-25fb327ada9e"></a>

## Transformer PBT 调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pbt_transformers.py` | L1 失败 | Jittor 失败 (`6a0dc4d2ddf1`) · PyTorch 失败 (`114324a718c1`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pbt_transformers)

<a id="task-0b1cb409cce7"></a>

## DCGAN PBT 调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `pbt_dcgan_mnist_func.py` | L1 失败 | Jittor 失败 (`fef9dcec28bb`) · PyTorch 失败 (`fda18bddbbc6`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pbt_dcgan_mnist)

<a id="task-ebf3b19687c6"></a>

## Lightning 模型调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `mnist_ptl_mini.py`<br>`92efde5b` · Lightning Tune，合成灰度图（训练 128 张、测试 64 张），1 次试验，1 轮<br>`5683a577` · Lightning Tune，合成灰度图（训练 128 张、测试 64 张），1 次试验，1 轮<br>`2f78cfaa` · Lightning Tune，合成灰度图（训练 128 张、测试 64 张），1 次试验，1 轮<br>`c4d276d9` · Lightning Tune，合成灰度图（训练 128 张、测试 64 张），1 次试验，1 轮 · layer_1=32, layer_2=64, lr=0.001, batch_size=32<br>L2/L3 · `c4d276d9` · Lightning 1.9.5，合成 MNIST，批量 32 · 1 个进程 · x86_64 | 基线 L1 失败<br>锁定版 92efde5b 合成数据 失败<br>5683a577 合成数据 失败<br>2f78cfaa 合成数据 失败<br>c4d276d9 合成数据 通过<br>FP32 L2 通过，L3 超差<br>FP64 L2/L3 通过 | Jittor 失败 (`86eb2f82675d`) · PyTorch 通过 (`96e32324146b`)<br>Jittor 失败 (`f3c14b375a1a`) · PyTorch 通过 (`9da3087162eb`)<br>Jittor 失败 (`b45a5caf4219`) · PyTorch 通过 (`c1456ee243d4`)<br>Jittor 失败 (`2375acac0c4b`) · PyTorch 通过 (`ceff4123446e`)<br>Jittor 通过 (`8bc8bff732ea`) · PyTorch 通过 (`dab6d87bb364`)<br>FP32 · 5.31e-06 / 5.31e-06 / 5.31e-06 · 所选路径不含恢复 · `9bd5036b2709` · [运行当前配置](training.md) · `mnist_ptl_mini` · 第 1 步 `updated/layer_1.weight`<br>FP64 · 9.37e-16 / 2.55e-15 / 4.25e-15 · 所选路径不含恢复 · `a73e92a077ac` · [运行当前配置](training.md) · `mnist_ptl_mini`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](workflows.md) · `examples/run_workflow.py lightning`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/mnist_ptl_mini.py)

<a id="task-5a5bd1da60d1"></a>

## LightGBM 模型调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `lightgbm_example.py` | L1 通过† | Jittor 通过 (`90499d7f6580`) · PyTorch 通过 (`b1cd94b33026`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/lightgbm_example.py)

<a id="task-08406c58aaee"></a>

## XGBoost 模型调参与资源调整

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `xgboost_example.py` | L1 通过† | Jittor 通过 (`af15dc6e13c5`) · PyTorch 通过 (`ddd3a9af4933`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/xgboost_example.py)

<a id="task-d16885483234"></a>

## TensorFlow 分布式训练入门

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tensorflow_quick_start.py` | L1 通过† | Jittor 通过 (`3caa44cfb91f`) · PyTorch 通过 (`29460bd27e98`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tensorflow_quick_start.py)

<a id="task-aff3e150c344"></a>

## TensorFlow 图像分类训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tensorflow_mnist_example.py` | L1 通过† | Jittor 通过 (`d2fe04837445`) · PyTorch 通过 (`44b065c8ac2d`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tensorflow_mnist_example.py)

<a id="task-e855eede94fb"></a>

## TensorFlow 自编码器训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tensorflow_autoencoder_example.py` | L1 失败 | Jittor 失败 (`209de6f32745`) · PyTorch 失败 (`354417d2ab05`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tensorflow_autoencoder_example.py)

<a id="task-ac5e8a48e2f1"></a>

## TensorFlow 分布式训练调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tune_tensorflow_mnist_example.py` | L1 通过† | Jittor 通过 (`5e934ceffdd9`) · PyTorch 通过 (`fb9f8a399214`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tune_tensorflow_mnist_example.py)

<a id="task-0b0d4bb11e1e"></a>

## TensorFlow 与 Keras 模型调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tf_mnist_example.py` | L1 通过† | Jittor 通过 (`5a9764cd073a`) · PyTorch 通过 (`278696e82067`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/tf_mnist_example.py)

<a id="task-d610dc6e5fd9"></a>

## Horovod 分布式训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `horovod_pytorch_example.py` | L1 前置阻塞 | Jittor 前置阻塞 (`d625c4f2f2e2`) · PyTorch 通过 (`30de8b73c304`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `horovod_pytorch_example.py` | L1 前置阻塞 | Jittor 前置阻塞 (`4053bf8277ae`) · PyTorch 通过 (`1c2197c8d97e`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/horovod/horovod_pytorch_example.py)

<a id="task-0cb51454076f"></a>

## Horovod 训练调参

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `horovod_tune_example.py` | L1 前置阻塞 | Jittor 前置阻塞 (`7b0f845af413`) · PyTorch 通过 (`18ab51768761`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `horovod_tune_example.py` | L1 前置阻塞 | Jittor 前置阻塞 (`2219171d629b`) · PyTorch 通过 (`98061e429cd0`) | 锁定版及其他配置 |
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
| CPU | L1 · `e05f8d44` · `vpg_custom_algorithm.py`<br>L2/L3 · `92efde5b` · VPG · 10 回合 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`780ffcaa668f`) · PyTorch 通过 (`42472a55d7c6`)<br>FP32 · 1.79e-07 / 9.54e-07 / 1.19e-07 · 所选路径不含恢复 · `16f650e92786` · [运行当前配置](training.md) · `vpg_custom_algorithm`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `vpg_custom_algorithm.py`<br>L2/L3 · `92efde5b` · VPG · 10 回合 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`1fdd65b66e7f`) · PyTorch 通过 (`fa567c0bcea6`)<br>FP32 · 1.64e-07 / 1.19e-07 / 9.54e-07 · 所选路径不含恢复 · `ceaa6f12e6d5` · [运行当前配置](training.md) · `vpg_custom_algorithm`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/algorithms/vpg_custom_algorithm.py)

<a id="task-11db2d00e3ef"></a>

## 共享数据 Actor 的 APPO 算法

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `appo_custom_algorithm_w_shared_data_actor.py`<br>L2/L3 · `92efde5b` · APPO，共享 Actor 每步传递 63 个奖励 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`1b09f3a056db`) · PyTorch 通过 (`8b79a7b8ac6d`)<br>FP32 · 1.43e-06 / 0.000183 / 7.63e-06 · 所选路径不含恢复 · `be33ab08ca01` · [运行当前配置](training.md) · `appo_custom_algorithm_w_shared_data_actor`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `appo_custom_algorithm_w_shared_data_actor.py`<br>L2/L3 · `92efde5b` · APPO，共享 Actor 每步传递 63 个奖励 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`d4ecb2069095`) · PyTorch 通过 (`3df0fcacb0ef`)<br>FP32 · 1.91e-06 / 0.000153 / 0.000122 · 所选路径不含恢复 · `8b61b67e2c32` · [运行当前配置](training.md) · `appo_custom_algorithm_w_shared_data_actor`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](workflows.md) · `examples/run_workflow.py appo`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/algorithms/appo_custom_algorithm_w_shared_data_actor.py)

<a id="task-22234902830e"></a>

## MAML 元学习

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `maml_lr_supervised_learning.py`<br>L2/L3 · `92efde5b` · MAML，内外层各 5 个样本 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`41806a237590`) · PyTorch 通过 (`e743bea27480`)<br>FP32 · 2.38e-07 / 1.79e-07 / 3.58e-07 · 所选路径不含恢复 · `55cde0c90385` · [运行当前配置](training.md) · `maml_lr_supervised_learning`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/algorithms/maml_lr_supervised_learning.py)

<a id="task-c1fe3a9af7b0"></a>

## 计数式探索奖励

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `count_based_curiosity.py`<br>L2/L3 · `92efde5b` · PPO · 256 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`a8baba249618`) · PyTorch 通过 (`9895043cef83`)<br>FP32 · 2.38e-07 / 2.38e-07 / 1.19e-07 · 所选路径不含恢复 · `4e8a3ba0add6` · [运行当前配置](training.md) · `count_based_curiosity`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `count_based_curiosity.py`<br>L2/L3 · `92efde5b` · PPO · 256 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`cac6fe75caa4`) · PyTorch 通过 (`311be93dcbbf`)<br>FP32 · 1.19e-07 / 2.38e-07 / 1.19e-07 · 所选路径不含恢复 · `242bca2c0f5f` · [运行当前配置](training.md) · `count_based_curiosity`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curiosity/count_based_curiosity.py)

<a id="task-4f2c75d6ee0d"></a>

## 距离式探索奖励

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `euclidian_distance_based_curiosity.py`<br>L2/L3 · `92efde5b` · PPO · 256 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32（原始批次） L2/L3 通过<br>FP32（固定环境种子） L2 通过，L3 超差<br>FP64（固定环境种子） L2/L3 通过 | Jittor 通过 (`79016280d121`) · PyTorch 通过 (`9da37ba03246`)<br>FP32（原始批次） · 7.41e-07 / 9.54e-07 / 9.54e-07 · 所选路径不含恢复 · `c8c5c6491fcb` · [运行当前配置](training.md) · `euclidian_distance_based_curiosity`<br>FP32（固定环境种子） · 3.74e-06 / 3.74e-06 / 3.74e-06 · 所选路径不含恢复 · `a00914be24b2` · [运行当前配置](training.md) · `euclidian_distance_based_curiosity` · 第 1 步 `updated/encoder.actor_encoder.net.mlp.2.weight`<br>FP64（固定环境种子） · 1.78e-15 / 1.78e-15 / 7.9e-10 · 所选路径不含恢复 · `beb10afa9ab7` · [运行当前配置](training.md) · `euclidian_distance_based_curiosity`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `euclidian_distance_based_curiosity.py`<br>L2/L3 · `92efde5b` · PPO · 256 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32（原始批次） L2/L3 通过<br>FP32（固定环境种子） L2/L3 通过<br>FP64（固定环境种子） L2/L3 通过 | Jittor 通过 (`04619e210763`) · PyTorch 通过 (`b7e4a0d44676`)<br>FP32（原始批次） · 9.54e-07 / 9.54e-07 / 9.54e-07 · 所选路径不含恢复 · `70bda08fbe2c` · [运行当前配置](training.md) · `euclidian_distance_based_curiosity`<br>FP32（固定环境种子） · 1.1e-06 / 1.11e-06 / 1.11e-06 · 所选路径不含恢复 · `da5c269e3ad3` · [运行当前配置](training.md) · `euclidian_distance_based_curiosity`<br>FP64（固定环境种子） · 1.78e-15 / 1.64e-15 / 7.9e-10 · 所选路径不含恢复 · `e1c6c7b5e742` · [运行当前配置](training.md) · `euclidian_distance_based_curiosity`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curiosity/euclidian_distance_based_curiosity.py)

<a id="task-c511febc74e3"></a>

## 内在好奇心模型探索

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `intrinsic_curiosity_model_based_curiosity.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU<br>L2/L3 · `92efde5b` · PPO · 64 环境步，策略与好奇心模块 · 1 个进程 · AMD EPYC 7763 64-Core Processor | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 通过<br>FP32 L2/L3 通过 | Jittor 失败 (`5e8d17b56cab`) · PyTorch 通过 (`d977e20b9508`)<br>Jittor 通过 (`1a3782379360`) · PyTorch 通过 (`79886460c1cd`)<br>Jittor 失败 (`ee00129237e5`) · PyTorch 通过 (`427a0b379911`)<br>Jittor 通过 (`fde59ddbcd15`) · PyTorch 通过 (`70d1c519fa4d`)<br>FP32 · 7.93e-07 / 7.97e-07 / 7.99e-07 · 所选路径不含恢复 · `f0330223d905` · [运行当前配置](training.md) · `intrinsic_curiosity_model_based_curiosity`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `intrinsic_curiosity_model_based_curiosity.py`<br>`92efde5b` · 在 Torch 模型配置中显式选用 ReLU<br>`2f78cfaa` · 代表配置<br>`2f78cfaa` · 在 Torch 模型配置中显式选用 ReLU<br>L2/L3 · `92efde5b` · PPO · 64 环境步，策略与好奇心模块 · 1 个进程 · NVIDIA GeForce RTX 4090 | 基线 L1 失败<br>锁定版 92efde5b 显式激活层 通过<br>2f78cfaa 代表配置 失败<br>2f78cfaa 显式激活层 通过<br>FP32 L2/L3 通过 | Jittor 失败 (`3b6c3d464fdd`) · PyTorch 通过 (`7508aa723cb5`)<br>Jittor 通过 (`7af7461b776d`) · PyTorch 通过 (`d704b1beffa3`)<br>Jittor 失败 (`169352b29111`) · PyTorch 通过 (`f1ff69d3999a`)<br>Jittor 通过 (`8805ba03fe86`) · PyTorch 通过 (`f54e2314f753`)<br>FP32 · 5.18e-07 / 5.18e-07 / 5.18e-07 · 所选路径不含恢复 · `7a8cc7e404e5` · [运行当前配置](training.md) · `intrinsic_curiosity_model_based_curiosity`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](rllib-config.md#activations) · `intrinsic_curiosity_model_based_curiosity.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curiosity/intrinsic_curiosity_model_based_curiosity.py)

<a id="task-af87df8a3b3c"></a>

## 课程学习

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `curriculum_learning.py`<br>L2/L3 · `92efde5b` · PPO · 256 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`2c138f668930`) · PyTorch 通过 (`bf0c596fc730`)<br>FP32 · 3.87e-07 / 4.02e-07 / 4.1e-07 · 所选路径不含恢复 · `e0a038d3e079` · [运行当前配置](training.md) · `curriculum_learning`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `curriculum_learning.py`<br>L2/L3 · `92efde5b` · PPO · 256 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过 | Jittor 通过 (`9d51cf433a92`) · PyTorch 通过 (`15f52c6f87e7`)<br>FP32 · 2.27e-07 / 2.35e-07 / 2.38e-07 · 所选路径不含恢复 · `7b3bb14647ba` · [运行当前配置](training.md) · `curriculum_learning`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curriculum)

<a id="task-ac7093851605"></a>

## 分层强化学习

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `hierarchical_training.py`<br>L2/L3 · `92efde5b` · PPO · 512 环境步 · 1 个进程 · AMD EPYC 7763 64-Core Processor | L1 通过<br>FP32 L2 通过，L3 超差<br>FP64 L2/L3 通过 | Jittor 通过 (`63b55a0736f8`) · PyTorch 通过 (`ebf8133d75e4`)<br>FP32 · 3.28e-06 / 3.3e-06 / 3.31e-06 · 所选路径不含恢复 · `269e676538cb` · [运行当前配置](training.md) · `hierarchical_training` · 第 1 步 `updated/high_level_policy/pi.net.mlp.0.weight`<br>FP64 · 2.35e-15 / 2.41e-15 / 2.47e-15 · 所选路径不含恢复 · `9d3031086581` · [运行当前配置](training.md) · `hierarchical_training`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| CUDA | L1 · `e05f8d44` · `hierarchical_training.py`<br>L2/L3 · `92efde5b` · PPO · 512 环境步 · 1 个进程 · NVIDIA GeForce RTX 4090 | L1 通过<br>FP32 L2/L3 通过<br>FP64 L2/L3 通过 | Jittor 通过 (`f123ca98ad7c`) · PyTorch 通过 (`9ea4cf0afefe`)<br>FP32 · 9.54e-07 / 9.54e-07 / 9.54e-07 · 所选路径不含恢复 · `c5c2d1468eb8` · [运行当前配置](training.md) · `hierarchical_training`<br>FP64 · 3.72e-15 / 3.92e-15 / 3.99e-15 · 所选路径不含恢复 · `137997492695` · [运行当前配置](training.md) · `hierarchical_training`<br>[三步最大绝对差](testing.md#training-comparisons) | 其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/hierarchical)

<a id="task-35fac7b314d6"></a>

## 无人机航点控制

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `quadx_waypoints.py` | L1 失败 | Jittor 失败 (`2c4cc372f4b9`) · PyTorch 失败 (`ce04efff26f5`) | 锁定版及其他配置 |
| CUDA | L1 · `e05f8d44` · `quadx_waypoints.py` | L1 失败 | Jittor 失败 (`8550818b866e`) · PyTorch 失败 (`e866ea8b09f7`) | 锁定版及其他配置 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/quadx_waypoints.py)

<a id="task-041e3f380891"></a>

## 训练数据预取与传输测速

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | — | 未验证 | — | 其他配置 |
| CUDA | L1 · `e05f8d44` · `auto_pipeline_for_host_to_device_data_transfer.py` | L1 失败 | Jittor 失败 (`04947abc88c2`) · PyTorch 失败 (`bae7a9a6db13`) | 锁定版及其他配置 |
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
| CPU | L1 · `e05f8d44` · `sklearn_quickstart.py` | L1 通过† | Jittor 通过 (`0fcd073f79b3`) · PyTorch 通过 (`279b87785c00`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](upstream-guide.md#arguments) · `tools/example_command.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/sklearn_quickstart.py)

<a id="task-1caf5e4bc21f"></a>

## TensorFlow 模型服务

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `tutorial_tensorflow.py` | L1 通过† | Jittor 通过 (`65e2a75f61c5`) · PyTorch 通过 (`3836935f2097`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](workflows.md) · `examples/run_workflow.py tensorflow`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/tutorial_tensorflow.py)

<a id="task-08f0e69257b4"></a>

## 旧版参数化动作空间

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `parametric_actions_cartpole.py` | L1 失败 | Jittor 失败 (`b214b788a59b`) · PyTorch 失败 (`743b5a14d621`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/parametric_actions_cartpole.py)

<a id="task-60584041fd3f"></a>

## 旧版注意力策略训练

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `attention_net_supervised.py` | L1 失败 | Jittor 失败 (`1ee0d096dac9`) · PyTorch 失败 (`2da82ee6fd1b`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/attention_net_supervised.py)

<a id="task-590d78ddfdd2"></a>

## 旧版策略连接器推理

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `run_connector_policy.py` | L1 通过 | Jittor 通过 (`939ab6cbd1f1`) · PyTorch 通过 (`05344cf3a2c6`) | 锁定版及其他配置 |
| CUDA | — | 未验证 | — | 待目标硬件执行 |
| ROCm | — | 未验证 | — | 待目标硬件执行 |
| Ascend | — | 未验证 | — | 待目标硬件执行 |

[运行](rllib-config.md#legacy) · `run_connector_policy.py`


[官方示例](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/connectors/run_connector_policy.py)

<a id="task-67ccdaa5cdd5"></a>

## 旧版检查点自博弈

| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |
|---|---|---|---|---|
| CPU | L1 · `e05f8d44` · `self_play_with_policy_checkpoint.py` | L1 失败 | Jittor 失败 (`86fea2e4eaee`) · PyTorch 失败 (`a29f30e2118f`) | 锁定版及其他配置 |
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
