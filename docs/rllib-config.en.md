# RLlib example configurations

[中文](rllib-config.md) · [English](rllib-config.en.md)

Start in the [CPU environment](quickstart.en.md) with the Jittor Torch shim enabled. Run each command from Bash. Keep a clean Ray checkout and use a new copy for configuration changes. Keep the current directory at `rllib` for relative dataset paths.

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

## Select activation classes

In the files under `$EX`, set each field below to the string `"ReLU"`. Add missing fields explicitly for `DefaultModelConfig`, since omitted fields can default to `"relu"`. Keep other parameters unchanged. In your own code, pass the relevant configuration through `torch_model_config` before constructing the module. The helper does not intercept Ray calls.

| File | Configuration | Fields |
|---|---|---|
| `rl_modules/action_masking_rl_module.py` | `RLModuleSpec.model_config` | `head_fcnet_activation` |
| `connectors/frame_stacking.py` | `DefaultModelConfig` | `conv_activation`, `head_fcnet_activation` |
| `connectors/mean_std_filtering.py` | `DefaultModelConfig` | `fcnet_activation`, `conv_activation`, `head_fcnet_activation` |
| `offline_rl/offline_rl.py` | `q_model_config`, `policy_model_config` | `fcnet_activation` |
| `offline_rl/train_w_bc_finetune_w_ppo.py` | `MLPEncoderConfig`, `MLPHeadConfig` × 2 | `hidden_layer_activation` |
| `curiosity/intrinsic_curiosity_model_based_curiosity.py` | `ICM_MODULE_ID` → `model_config` | `feature_net_activation`, `inverse_net_activation`, `forward_net_activation` |

## CPU commands

Frame stacking requires the Pong environment. The offline CQL example reads `tests/data/pendulum/enormous.zip` and sets an internal training loop of up to five iterations. The CLI limit alone does not constrain that loop.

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

BC followed by PPO also needs `tests/data/cartpole/cartpole-v1_large` relative to the `rllib` directory. The pinned Jittor revision has an outstanding failure in this example. The activation setting alone is insufficient for the complete run.

## Legacy connectors

If the installed Ray wheel omits `connectors.prepare_checkpoint`, add the pinned example directory to the legacy package search path in a separate process. This also applies to native PyTorch.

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
