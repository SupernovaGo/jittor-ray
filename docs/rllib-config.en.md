# RLlib example configurations

[中文](rllib-config.md) · [English](rllib-config.en.md)

Start in the [CPU environment](quickstart.en.md) with the Jittor Torch shim enabled. Run each command from Bash. Keep a clean Ray checkout and use a new copy for configuration changes. Keep the current directory at `rllib` for relative dataset paths.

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

## Optional RLlib activation lookup

For the pinned Ray 2.48.0 wheel, enable this in the Jittor environment **before starting Python or Ray workers**. Use it when RLlib expects a layer constructor but a lowercase lookup finds a function taking an input tensor.

```bash
export JITTOR_RAY_RLLIB_ACTIVATIONS=1
jittor-ray doctor --runtime
```

The plugin checks the Ray version, commit and resolver source. Only Torch lookups for `relu`, `elu` or `silu` that resolve to a callable other than a class are retried with the layer name. Existing callables, other frameworks and native Torch keep their original behavior. Make the installed package and environment available to each worker. To disable it, unset the variable and start fresh processes. An explicit configuration remains available below. With the plugin enabled, leave the scripts under `$EX` unchanged and skip the manual edits below. Use a separate native PyTorch environment with the plugin disabled for comparison.

A separate run used the original Ray 2.48.0 scripts on both backends. The four online examples below completed on CPU and single-GPU CUDA. Offline CQL and BC followed by PPO completed on CPU. The BC/PPO run used Jittor `c4d276d9`, and the other runs used `92efde5b`. These checks cover script completion. The training comparisons and earlier explicit-configuration results have separate scopes.

## Select activation classes

With the plugin disabled, edit only the copies under `$EX`. Set each field below to the string `"ReLU"`. Add missing fields explicitly for `DefaultModelConfig`, since omitted fields can default to `"relu"`. Keep other parameters unchanged. In your own code, pass the relevant configuration through `torch_model_config` before constructing the module. The helper does not intercept Ray calls.

| File | Configuration | Fields |
|---|---|---|
| `rl_modules/action_masking_rl_module.py` | `RLModuleSpec.model_config` | `head_fcnet_activation` |
| `connectors/frame_stacking.py` | `DefaultModelConfig` | `conv_activation`, `head_fcnet_activation` |
| `connectors/mean_std_filtering.py` | `DefaultModelConfig` | `fcnet_activation`, `conv_activation`, `head_fcnet_activation` |
| `offline_rl/offline_rl.py` | `q_model_config`, `policy_model_config` | `fcnet_activation` |
| `offline_rl/train_w_bc_finetune_w_ppo.py` | `MLPEncoderConfig`, `MLPHeadConfig` × 2 | `hidden_layer_activation` |
| `curiosity/intrinsic_curiosity_model_based_curiosity.py` | `ICM_MODULE_ID` → `model_config` | `feature_net_activation`, `inverse_net_activation`, `forward_net_activation` |

## Action masking, frame stacking, mean/std filtering and curiosity

Run these four examples on CPU or on one CUDA device. For CPU, keep GPUs hidden and set `learner_gpus=0`. For CUDA, start in a fresh shell with the [CUDA environment](quickstart.en.md#fashion), keep the single GPU assigned to the job visible and omit the CPU-only `CUDA_VISIBLE_DEVICES=""` above. Set `learner_gpus=1`. Keep the same source checkout, working directory and activation method on both devices.

```bash
jittor-ray find action_masking_rl_module.py --device cuda
```

If you enable the plugin for these four examples, keep the files under `$EX` unchanged and skip the manual field edits. To use the explicit settings instead, start a fresh process with the plugin disabled.

The printed command uses `EX` from the setup above. Frame stacking additionally requires the Pong environment.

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

## Offline training on CPU

CQL reads `tests/data/pendulum/enormous.zip` and runs an internal loop of up to five iterations. The CLI limit alone does not constrain that loop.

```bash
python "$EX/offline_rl/offline_rl.py" --stop-iters=1
```

BC followed by PPO needs `tests/data/cartpole/cartpole-v1_large` under `rllib`. The quickstart pin has a known failure. For this example, use a separate CPU environment built from Jittor `c4d276d954fcfa76fbaa3e608c10d6eb65566e64` with its own shim and cache. Only edit the three hidden activations in the copy if you choose manual configuration. The script checks returns of at least 200 before fine-tuning and 250 after fine-tuning.

```bash
python "$EX/offline_rl/train_w_bc_finetune_w_ppo.py" --num-cpus=8 --num-env-runners=0 \
  --num-learners=0 --num-gpus-per-learner=0 --framework=torch
```

<a id="legacy"></a>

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
