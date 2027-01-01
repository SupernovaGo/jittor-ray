# RLlib 示例配置

[中文](rllib-config.md) · [English](rllib-config.en.md)

从[快速入门](quickstart.md)中的 Jittor CPU 兼容环境开始，在 Bash 中执行。保留 Ray 官方文件，仅在新副本中设置参数。后续命令保持在 `rllib` 目录下运行，以便解析相对数据路径。

```bash
python -m pip install 'ray[rllib]==2.48.0' ale-py==0.10.2 opencv-python-headless==4.10.0.84
export CUDA_VISIBLE_DEVICES="" RAY_TRAIN_V2_ENABLED=0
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

## 指定激活层

在 `$EX` 下的示例副本中，将表内字段设为字符串 `"ReLU"`。`DefaultModelConfig` 有些字段默认是 `"relu"`，即使原文没写也要显式补上。其余设置不变。自己的代码可以在构造模块前调用 `torch_model_config` 转换相应配置。该函数不会自动拦截 Ray 调用。

| 文件 | 配置位置 | 字段 |
|---|---|---|
| `rl_modules/action_masking_rl_module.py` | `RLModuleSpec.model_config` | `head_fcnet_activation` |
| `connectors/frame_stacking.py` | `DefaultModelConfig` | `conv_activation`, `head_fcnet_activation` |
| `connectors/mean_std_filtering.py` | `DefaultModelConfig` | `fcnet_activation`, `conv_activation`, `head_fcnet_activation` |
| `offline_rl/offline_rl.py` | `q_model_config`, `policy_model_config` | `fcnet_activation` |
| `offline_rl/train_w_bc_finetune_w_ppo.py` | `MLPEncoderConfig`, `MLPHeadConfig` × 2 | `hidden_layer_activation` |
| `curiosity/intrinsic_curiosity_model_based_curiosity.py` | `ICM_MODULE_ID` → `model_config` | `feature_net_activation`, `inverse_net_activation`, `forward_net_activation` |

## CPU 运行命令

帧堆叠示例需要 Pong 环境。离线 CQL 示例读取 `tests/data/pendulum/enormous.zip`，源码内还有最多 5 轮的训练循环，命令行的迭代参数无法单独限制该循环。

```bash
args=(--enable-new-api-stack --framework=torch --num-cpus=8 --stop-iters=1
      --stop-timesteps=4000 --num-env-runners=0 --num-learners=0
      --num-gpus-per-learner=0 --no-tune)
python "$EX/rl_modules/action_masking_rl_module.py" "${args[@]}"
python "$EX/connectors/mean_std_filtering.py" "${args[@]}"
python "$EX/curiosity/intrinsic_curiosity_model_based_curiosity.py" "${args[@]}"
python -c 'import ale_py, gymnasium, runpy, sys
gymnasium.register_envs(ale_py)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")' "$EX/connectors/frame_stacking.py" "${args[@]}"
python "$EX/offline_rl/offline_rl.py" --stop-iters=1
```

行为克隆与 PPO 微调还依赖 `rllib` 目录下的 `tests/data/cartpole/cartpole-v1_large`。此示例在仓库固定的 Jittor 版本上仍有失败记录，仅修改激活层配置无法保证完成训练。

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
