# 测试与验收

[English](testing.en.md)

在两个环境中分别执行官方原始测试：

```bash
python tools/run_upstream_tests.py --backend jittor --output "$STATE/official-jittor.json"
python tools/run_upstream_tests.py --backend torch --output "$STATE/official-torch.json"
```

`--node` 可重复指定锁定的官方节点。默认节点如下。运行保留官方配置和 conftest，并校验安装包执行模块与上游提交的哈希。

- `python/ray/air/tests/test_torch_tensor_utils.py::test_move_tensors_to_device`
- `python/ray/air/tests/test_torch_tensor_utils.py::test_move_invalid_batch_type`
- `python/ray/train/tests/test_torch_checkpoint.py::test_from_state_dict`
- `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_invalid_args`
- `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_single_tensor`
- `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_single_tensor_dtype`
- `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_single_tensor_columns`
- `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_multi_input`
- `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_multi_input_single_dtype`
- `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_multi_input_multi_dtype`
- `python/ray/train/tests/test_torch_utils.py::test_contains_tensor`

Ray wheel 未分发官方 `ray.tests` fixture 包；运行器加载其原始快照，运行库仍来自安装的 wheel。

<a id="acceptance-criteria"></a>

## 验收标准

| 等级 | 证据 |
|---|---|
| L1 | 选定官方 API 执行完成，setup/call/teardown 全部通过。 |
| L2 | 独立原生参考，相同权重/输入/dtype/device；对比输出、全部参数与输入梯度，预先声明 atol/rtol。 |
| L3 | 三步 loss、参数与梯度轨迹；适用时验证 checkpoint 恢复。 |
| L4 | 代表规模、同步计时、内存及明确性能目标。 |

每项任务选择可运行代表配置，记录模型/checkpoint、规模、dtype、物理设备、容差与目标等级。其他变体保持未验证。CPU、CUDA、ROCm、Ascend 分别验收，记录节点和 worker 的实际张量位置及零 fallback。

本地示例使用 Linear 模型，权重固定 0.25、bias 0.1，SGD lr=0.05，三步训练，batch=4、width=2、float32；atol=1e-6、rtol=1e-5。Ray Train 执行 TorchCheckpoint 保存与恢复。全部输出、梯度和更新参数均实际求值并检查 CPU 位置。

未验证：缺少匹配执行证据。部分验证：所列配置已通过。阻塞：存在待满足前置条件或待解决失败。跳过与预期失败单独记录。

[当前结果](validation.md)

CPU nightly 重跑选定的 11 个官方节点及三步数值示例。默认运行器使用同一回归范围。

## Ray worker 设备检查

在独立的 Jittor 和原生 PyTorch 环境中分别运行。CUDA 检查在已分配一张 GPU 的作业中执行。CPU 检查可以省略 `--device`。

使用 CUDA 时，在具备 CUDA 编译环境的新作业终端中保留调度器分配的 GPU。快速入门中的 CPU 环境变量会隐藏 GPU 并禁用 NVCC。Jittor 环境的 `JITTOR_SOURCE_ROOT` 应指向锁定提交的干净源码目录。

```bash
python tools/run_ray_worker.py --backend jittor --device cuda --output "$STATE/worker-jittor.json"
python tools/run_ray_worker.py --backend torch --device cuda --output "$STATE/worker-torch.json"
```

脚本启动本地 Ray 节点并在独立 worker 进程里执行 float32 前向和反向。JSON 记录 Ray 分配的 GPU ID、worker 的可见设备、解释器、框架导入路径、张量设备、loss 和梯度。Jittor 检查额外要求零后端 fallback。这项检查覆盖 Ray worker 的设备分配和基本计算。官方测试、`TorchTrainer` 和多卡通信各有独立的验收范围。

## RLlib 激活层解析

安装集成包及 Ray RLlib 2.48.0，在独立 Jittor CPU 环境中用两个新进程分别验证。开关关闭时检查临时注册及原函数恢复。开关开启时检查主进程和 Ray 工作进程中的三种激活层构造器。在未启用兼容前端的原生 CPU 环境中，将第二条命令改为 `--backend torch` 复测，原生解析函数应保持不变。

```bash
CUDA_VISIBLE_DEVICES="" JITTOR_RAY_RLLIB_ACTIVATIONS=0 python tools/check_rllib_activation.py --backend jittor
CUDA_VISIBLE_DEVICES="" JITTOR_RAY_RLLIB_ACTIVATIONS=1 python tools/check_rllib_activation.py --backend jittor
```

<a id="training-comparisons"></a>

## 官方示例的训练对照

[验证页](validation.md)按设备列出代表配置。L2 和 L3 使用 Ray 2.48.0、Jittor（默认 `92efde5b`，Lightning 调参使用 `c4d276d9`）和独立的 PyTorch 2.11.0+cu128。每组在同一设备上先跑原生参考，再用独立进程重复原生参考并运行 Jittor。种子为 2026。检查初始权重、输入、形状、类型和张量位置，逐进程核对 Jittor 回退计数为零。原生重复的三步最大绝对差均为零。

- L2 比较首次更新前的输出、损失、全部可训练参数梯度与可微输入梯度。整数词元检查输入值和嵌入参数梯度。
- L3 继续检查连续三步的损失、梯度、更新后参数和步骤衔接。需要恢复的路径单列恢复范围。只恢复权重的结果不涵盖优化器状态。Accelerate 在锁定版保存整模型时中断，保留数值记录，未计通过。
- 每个元素须满足 `|候选值 − 参考值| ≤ 1e-6 + 1e-5 × |参考值|`。三列数字依次为第 1 至第 3 步跨字段、跨进程的最大绝对差。判定使用逐元素报告。若首步仅更新后参数超差，保留 L2 并标记 L3 超差。FP64 复测单列，原 FP32 结论保留。

Lightning 调参固定两层宽度 32、64，学习率 0.001。训练对照直接调用官方 Lightning 模型、数据模块和优化器，复用 L1 合成数据，执行前三步。调参搜索和验证回调不在训练数值对照范围内。自定义日志使用固定回报和实际策略损失核对输出，多策略进度报告检查策略映射及列名。

RLlib 在本地 Learner 中重放原生参考采集的经验及权重，核对策略输出、动作对数概率、损失及梯度，PPO 另核对价值输出。多策略按训练策略分别检查。常规 PPO 在一次迭代中重放三次，标有“三轮迭代”的配置和 VPG 每轮更新一次。范围限于选定训练批，未比较完整环境采样序列、训练收敛或性能。

[结构化记录](../support/results.json)中的 `training.records` 保存官方源码、测量代码、三次运行和比较报告的 SHA-256 摘要。验证页显示首份比较报告摘要的前 12 位。运行 `python tools/support_matrix.py` 可检查记录与生成页的一致性。原始张量和运行日志留在仓库外。
