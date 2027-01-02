# RLlib 示例配置

[中文](rllib-config.md) · [English](rllib-config.en.md)

从[快速入门](quickstart.md)中的 Jittor CPU 兼容环境开始，在 Bash 中执行。保留 Ray 官方文件，仅在新副本中设置参数。后续命令保持在 `rllib` 目录下运行，以便解析相对数据路径。

```bash
python -m pip install 'ray[rllib]==2.48.0' ale-py==0.10.2 opencv-python-headless==4.10.0.84
export RAY_TRAIN_V2_ENABLED=0
export CUDA_VISIBLE_DEVICES="" learner_gpus=0
mkdir -p "$STATE"
ray_src="$(mktemp -d "$STATE/ray.XXXXXX")"
git init "$ray_src"
git -C "$ray_src" remote add origin https://github.com/ray-project/ray.git
git -C "$ray_src" fetch --depth 1 --filter=blob:none origin 03491225d59a1ffde99c3628969ccf456be13efd
git -C "$ray_src" checkout FETCH_HEAD -- rllib/examples rllib/tests/data/pendulum/enormous.zip rllib/tests/data/cartpole/cartpole-v1_large
cd "$ray_src/rllib"
export EX="$(mktemp -d "$PWD/explicit-examples.XXXXXX")"
cp -R examples/. "$EX/"
```

<a id="activations"></a>

## 可选的 RLlib 激活层解析

当 RLlib 需要无参构造的层，却把小写名称解析为需要输入张量的函数时，可以在固定的 Ray 2.48.0 环境中使用这个开关。先安装集成包并启用 Jittor 前端，**在启动 Python 和 Ray 工作进程之前**设置。

```bash
export JITTOR_RAY_RLLIB_ACTIVATIONS=1
jittor-ray doctor --runtime
```

插件检查 Ray 版本、提交及解析函数所在文件的摘要。仅当 Torch 路径下的 `relu`、`elu`、`silu` 被解析成可调用的非类对象时，才改用对应的层名再次查找。用户传入的函数、其他框架和原生 PyTorch 保持原行为。每个工作进程都需要能访问集成包和同一环境设置。关闭时取消变量并重新启动进程。也可按下文直接配置。启用插件后，保持 `$EX` 下的脚本原样，跳过下方手动修改。原生 PyTorch 对照使用独立环境并关闭插件。

另一次复测在两端运行了 Ray 2.48.0 原始脚本。下方四个在线示例均在 CPU 和单卡 CUDA 上完成，离线 CQL、行为克隆与 PPO 微调均在 CPU 上完成。行为克隆与 PPO 微调使用 Jittor `c4d276d9`，其余使用 `92efde5b`。此处只确认脚本执行完成，显式配置结果和训练数值对照分别记录。

## 指定激活层

使用显式配置时保持插件关闭，在 `$EX` 下的示例副本中将表内字段设为字符串 `"ReLU"`。`DefaultModelConfig` 有些字段默认是 `"relu"`，即使原文没写也要显式补上。其余设置不变。自己的代码可以在构造模块前调用 `torch_model_config` 转换相应配置。该函数不会自动拦截 Ray 调用。

| 文件 | 配置位置 | 字段 |
|---|---|---|
| `rl_modules/action_masking_rl_module.py` | `RLModuleSpec.model_config` | `head_fcnet_activation` |
| `connectors/frame_stacking.py` | `DefaultModelConfig` | `conv_activation`, `head_fcnet_activation` |
| `connectors/mean_std_filtering.py` | `DefaultModelConfig` | `fcnet_activation`, `conv_activation`, `head_fcnet_activation` |
| `offline_rl/offline_rl.py` | `q_model_config`, `policy_model_config` | `fcnet_activation` |
| `offline_rl/train_w_bc_finetune_w_ppo.py` | `MLPEncoderConfig`, `MLPHeadConfig` × 2 | `hidden_layer_activation` |
| `curiosity/intrinsic_curiosity_model_based_curiosity.py` | `ICM_MODULE_ID` → `model_config` | `feature_net_activation`, `inverse_net_activation`, `forward_net_activation` |

## 策略动作掩码、观测帧堆叠、观测均值方差归一化和内在好奇心模型探索

这四个示例可以选择 CPU 或单卡 CUDA。CPU 保持 GPU 不可见，设置 `learner_gpus=0`。CUDA 在新终端按[快速入门](quickstart.md#fashion)配置 CUDA 环境，只保留调度器分配的一张可见 GPU，跳过上文的 `CUDA_VISIBLE_DEVICES=""`，设置 `learner_gpus=1`。两种设备使用相同的源码、工作目录和激活层配置方式。

```bash
jittor-ray find action_masking_rl_module.py --device cuda
```

这四个示例启用插件时，保持 `$EX` 下的文件原样，跳过上表中的手工修改。若选择显式配置，关闭插件后启动新进程。

查询输出的命令使用上文设置的 `EX`。帧堆叠还需要 Pong 环境。

```bash
args=(--enable-new-api-stack --framework=torch --num-cpus=8 --stop-iters=1
      --stop-timesteps=4000 --num-env-runners=0 --num-learners=0
      --num-gpus-per-learner="${learner_gpus:?Set learner_gpus to 0 or 1}" --no-tune)
python "$EX/rl_modules/action_masking_rl_module.py" "${args[@]}"
python "$EX/connectors/mean_std_filtering.py" "${args[@]}"
python "$EX/curiosity/intrinsic_curiosity_model_based_curiosity.py" "${args[@]}"
python -c 'import ale_py, gymnasium, runpy, sys
gymnasium.register_envs(ale_py)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")' "$EX/connectors/frame_stacking.py" "${args[@]}"
```

## CPU 离线训练

离线 CQL 示例读取 `tests/data/pendulum/enormous.zip`，源码内还有最多 5 轮的训练循环，命令行的迭代参数无法单独限制该循环。

```bash
python "$EX/offline_rl/offline_rl.py" --stop-iters=1
```

行为克隆与 PPO 微调需要 `rllib` 下的 `tests/data/cartpole/cartpole-v1_large`。快速入门的固定版本在此示例上仍有失败记录。请为此例使用 Jittor `c4d276d954fcfa76fbaa3e608c10d6eb65566e64` 单独建立 CPU 环境、兼容层目录和编译缓存。仅在选择手动配置时，按上表修改副本中的三处激活层配置。脚本要求微调前回报至少为 200，微调后至少为 250。

```bash
python "$EX/offline_rl/train_w_bc_finetune_w_ppo.py" --num-cpus=8 --num-env-runners=0 \
  --num-learners=0 --num-gpus-per-learner=0 --framework=torch
```

<a id="legacy"></a>

## 旧版连接器

如果 Ray 安装包缺少 `connectors.prepare_checkpoint`，在独立进程里将固定版源码的示例目录加入旧版包的搜索路径。原生 PyTorch 环境也适用。

```bash
python - <<'PY'
from pathlib import Path
import runpy
import ray.rllib.examples._old_api_stack as stack

root = Path("examples/_old_api_stack").resolve()
stack.__path__.append(str(root))
runpy.run_path(str(root / "connectors/run_connector_policy.py"), run_name="__main__")
PY
```
