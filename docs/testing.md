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

RLlib 中，即使框架种子相同，重新采样也可能改变学习器收到的输入。标有**固定环境种子**的记录在首次重置本地环境时使用种子 2026。标有**重新采样**的记录沿用未指定首次重置种子的配置。每次对照内部，两端都使用同一批经验和初始参数。FP64 复测沿用对应的原生 FP32 输入，容差和优化器参数不变。一个批次通过不能保证其他轨迹也通过。

[验证页](validation.md)按设备列出代表配置。L2 和 L3 使用 Ray 2.48.0、Jittor（默认 `92efde5b`，Lightning 调参和 ModelV2 迁移使用 `c4d276d9`）和独立的 PyTorch 2.11.0+cu128。每组在同一设备上先跑原生参考，再用独立进程重复原生参考并运行 Jittor。种子为 2026。检查初始权重、输入、形状、类型和张量位置，逐进程核对 Jittor 回退计数为零。原生重复的三步最大绝对差均为零。

- L2 比较首次更新前的输出、损失、全部可训练参数梯度与可微输入梯度。整数词元检查输入值和嵌入参数梯度。
- L3 继续检查连续三步的损失、梯度、更新后参数和步骤衔接。需要恢复的路径单列恢复范围。只恢复权重的结果不涵盖优化器状态。Accelerate 在锁定版保存整模型时中断，保留数值记录，未计通过。
- 除 FP16 专项外，每个元素须满足 `|候选值 − 参考值| ≤ 1e-6 + 1e-5 × |参考值|`。三列数字依次为第 1 至第 3 步跨字段、跨进程的最大绝对差。判定使用逐元素报告。若首步仅更新后参数超差，保留 L2 并标记 L3 超差。FP64 复测单列，原 FP32 结论保留。

Lightning 调参固定两层宽度 32、64，学习率 0.001。训练对照直接调用官方 Lightning 模型、数据模块和优化器，复用 L1 合成数据，执行前三步。调参搜索和验证回调不在训练数值对照范围内。自定义日志使用固定回报和实际策略损失核对输出，多策略进度报告检查策略映射及列名。

常规 RLlib 训练在本地 Learner 中重放原生参考采集的经验及权重，核对策略输出、动作对数概率、损失及梯度，PPO 另核对价值输出。多策略按训练策略分别检查。常规 PPO 在一次迭代中重放三次，标有“三轮迭代”的配置和 VPG 每轮更新一次。范围限于选定训练批，未比较完整环境采样序列、训练收敛或性能。

[结构化记录](../support/results.json)中的 `training.records` 保存官方源码、测量代码、三次运行和比较报告的 SHA-256 摘要。验证页显示首份比较报告摘要的前 12 位。运行 `python tools/support_matrix.py` 可检查记录与生成页的一致性。原始张量和运行日志留在仓库外。

按[训练对照指南](training.md)查询官方任务的设备、精度和采集方式。支持表中的“运行”链接启动示例。验证记录里的“复现对照”链接说明如何采集固定输入并检查数值误差。

策略检查点选择使用搜索网格中的一个学习率，将三轮实测结果及检查点交给 Tune，恢复第 2 步的模型权重。自定义实验核对两次权重恢复、阶段和评估字段。恢复后首次更新时，两端优化器都沿用了原学习率。分数 GPU 试验在 Ray 分配 0.5 GPU 的任务内运行一个本地学习器，仅一张 RTX 4090 可见。评估任务用固定观测比较策略输出，并对照相应训练版本的权重。好奇心任务固定状态转移，检查前向和逆向损失、内在奖励及两个模块的更新。

检查点选择和自定义实验的 FP64 复测中，Ray 恢复权重时经过 FP32 转换，原生端也无法逐位恢复 FP64。逐项验证恢复值与同样转换后的权重完全相等，并按原容差与保存值对照。ModelV2 迁移在独立的原生复测中关闭了 oneDNN，沿用首次 FP32 的输入、循环状态和初始参数。默认配置的更新超差单列保留。

并行评估用两个进程，目标为每轮 4 回合。CUDA 实测每轮 4 至 9 回合，原生重复时回合数也有变化。数值对照覆盖训练批、固定观测下的策略输出和评估权重版本，不比较异步采样回合数或回报。

单策略迁移使用同一份原生预训练权重，检查迁移后的双策略更新。OpenSpiel 只检查主策略与固定随机对手的训练批。环境恢复在第 3 步触发一次故障，检查子环境重启和后续策略更新。集中式价值函数用两条固定样本，核对对手输入梯度。第 3 步两条样本的价值损失均超过截断上限 10，价值分支梯度为零，独立的本地价值分支始终未参与训练。MAML 比较内层适应与外层更新。

离线 CQL 使用官方策略和损失，每步固定 256 条合成转移、正态噪声和均匀采样输入，检查策略、两个 Q 网络、熵系数和目标网络。行为克隆和 PPO 微调使用官方模型和学习器，每阶段各更新三步，按相同步号合并两阶段的最大绝对差。比较固定的 64 条合成样本，不涉及完整离线数据集或回报阈值。该训练对照使用 `92efde5b`，与 L1 在 `c4d276d9` 上验证回报阈值的配置分开记录。FP32 的行为克隆更新超差传递到了 PPO 初始参数。FP64 复测沿用相同初始权重，并检查经过 FP32 转换恢复后的 PPO 起点。

APPO 通过示例回调、共享 Actor 和连接器传递 63 个奖励，读取即删除，再补一个引导步。对照本地学习器的三次更新，目标网络保持不变。未验证异步调度和长期目标网络同步。

FP16 专项使用官方损失缩放倍数 1000 和 Adam 的 `eps=1e-4`，预设 `atol=1e-3`、`rtol=1e-2`。原生复跑一致，两端熵指标类型不同。独立复核保留的数组还发现第 1 步缩放梯度和第 2 步更新后权重超差。三步最大绝对差包括缩放后的量。
