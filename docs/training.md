# 复现训练对照

[English](training.en.md) · [验收标准](testing.md) · [任务与结果](validation.md)

在 jittor-ray 源码根目录运行。用官方示例文件名去掉 `.py` 后的部分查找配置。例如多智能体环境 `agents_act_in_sequence.py` 用 `agents_act_in_sequence` 查询。

```bash
python -m tools.training list agents_act_in_sequence
python -m tools.training list
```

每行依次列出示例、设备、精度、采集工具、训练进程数和 Jittor 提交。每组对照使用相同的设备类型和精度。RLlib 的训练进程数指本地学习器，评估进程单独启动。Accelerate 保存失败和 FP16 梯度超差的记录可在验收表查阅，当前工具未提供这两条路径。

每项对照只检查选定的训练过程，例如一次调参试验、小型本地数据集或学习器对固定批次的更新。日常运行示例可用[任务查询与启动命令](quickstart.md)，自己的模型可参照 [RLlib 配置](rllib-config.md)设置激活层，无需导入采集工具。

## 准备环境

按[安装与运行](quickstart.md)准备两个独立的 Python 环境，按[官方教程](upstream-guide.md#arguments)准备 `RAY_ROOT`。两端使用同一份 Ray 2.48.0 源码和安装包。将 jittor-ray 根目录加入两个环境的 `PYTHONPATH`，让 Ray 子进程能导入采集工具。不要把 Ray 源码目录加到该变量中。

原生对照使用 `torch==2.11.0+cu128`，包括 CPU 对照。视觉任务的原生环境配套 `torchvision==0.26.0+cu128`。Jittor 环境使用列表中的干净源码提交和对应的兼容层，设置 `JITTOR_SOURCE_ROOT`。切换提交或设备时使用独立的环境和编译缓存。视觉任务还需按[视觉库说明](quickstart.md#fashion)设置 `VISION_SOURCE`。

| 路径 | 额外依赖与输入 |
|---|---|
| RLlib | 两端准备 `ray[rllib]==2.48.0`。按示例需要安装 `pygame==2.6.1`、`pettingzoo==1.24.3`、`pymunk==6.9.0`、`ale-py==0.10.2`、`opencv-python-headless==4.10.0.84` 或 `open-spiel==1.5`。无显示器时设置 `SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy`。 MAML 在关闭绘图时仍需 `matplotlib==3.9.4`。 |
| FashionMNIST | 两端准备[同一份数据](quickstart.md#fashion)。 |
| `mnist_pytorch` | 两端传入 `--data`，目录内应有 MNIST 原始训练集的 `train-images-idx3-ubyte.gz` 和 `train-labels-idx1-ubyte.gz`。 |
| `transformers_torch_trainer_basic` | `transformers==4.46.3`、`datasets==3.1.0`、`accelerate==1.1.1`、`safetensors==0.4.5`。使用本地小词表、固定样本和单层 BERT。 |
| Lightning | TensorBoard 训练用 `pytorch-lightning==2.2.5`，`mnist_ptl_mini` 用 `1.9.5`。分开安装，配合 `torchmetrics==0.11.4` 和 `tensorboard==2.19.0`。调参路径使用离线生成的图像。 |

CUDA 任务只保留分配到的设备可见。多进程训练按[快速入门](quickstart.md#fashion)配置 NCCL。需要 `--data` 时，在两端传入同一数据目录的绝对路径。采集和比较使用同一版工具。Ray 检查点和回合记录可能包含序列化的 Python 对象，只读取自己生成并妥善保管的文件。

## 采集与比较

以下命令在同一台机器的两个终端执行。两个终端都设置以下变量。为每次完整采集选择新的仓库外路径。CUDA 任务需先分配列表中要求的设备，分数 GPU 示例使用一张可见卡。

```bash
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
export OUT="$STATE/parity-sample"
export CASE=agents_act_in_sequence DEVICE=cpu DTYPE=float32
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
```

先在原生 PyTorch 终端执行以下两次采集。原生环境不加载 Jittor 兼容层。

```bash
for role in torch torch-repeat; do
  python -m tools.training "$role" "$CASE" "$DEVICE" --dtype "$DTYPE" \
    --ray-source "$RAY_ROOT" --output "$OUT" || break
done
```

原生两次采集都成功后，在 Jittor 终端执行以下命令。

```bash
python -m tools.training jittor "$CASE" "$DEVICE" --dtype "$DTYPE" \
  --ray-source "$RAY_ROOT" --output "$OUT"
```

回到原生终端比较记录。

```bash
python -m tools.training compare "$CASE" "$DEVICE" --dtype "$DTYPE" --output "$OUT"
```

在 `$OUT/$CASE/$DEVICE/$DTYPE/` 查看 `comparison.json`。部分流程把原生重复报告单独写入 `repeat.json`。命令退出码非零时，先确认三次采集和原生重复检查是否成功，再查看首个超差字段。三步训练包含参数更新。L2 只比较首次更新前的结果，L3 还核对更新和验证表列出的恢复范围。

RLlib 的 PPO 和 VPG 在运行时采集原生经验，固定输入和初始权重后重放。新的采集可能产生不同的轨迹。需要 FP64 时，先在同一输出根目录完成对应的 FP32 原生采集，再将 `DTYPE` 改为 `float64`，重复三次采集和比较。RLlib 工具只从原生 FP32 记录复用输入与初始权重。ModelV2 迁移对照使用关闭 oneDNN 的原生 CPU 配置。验收表中的摘要对应原始实测，重新采集不会改写表格。

同一配置有多次采样记录时，命令优先使用固定环境种子的配置。旧记录的链接也指向当前采集方法，重新采集的输入可能与历史批次不同。对照结束前保留 `torch` 目录。探索奖励示例还会复用原生回合，在训练前核对奖励计算。
