"""Record the official CCPPO learning objective and three optimizer steps."""

import runpy

import numpy as np

from tools.fashion_parity import require, sha


def record(state):
    import torch

    role = state.role
    script = state.script
    fixture = state.fixture
    run = state.run
    trace = state.trace
    arrays = state.arrays
    cpu = state.cpu
    capture = state.capture

    from types import SimpleNamespace

    import gymnasium as gym
    from ray.rllib.algorithms.ppo import PPOConfig
    from ray.rllib.models import ModelCatalog
    from ray.rllib.policy.sample_batch import SampleBatch

    ns = runpy.run_path(str(script))
    ns["centralized_critic_postprocessing"].__globals__["args"] = SimpleNamespace(framework="torch")
    ModelCatalog.register_custom_model("cc_model", ns["TorchCentralizedCriticModel"])
    config = (
        PPOConfig()
        .api_stack(enable_env_runner_and_connector_v2=False, enable_rl_module_and_learner=False)
        .framework("torch")
        .training(model={"custom_model": "cc_model"})
        .env_runners(num_env_runners=0)
        .resources(num_gpus=0)
    )
    torch.manual_seed(2026)
    np.random.seed(2026)
    policy = ns["CCPPOTorchPolicy"](
        gym.spaces.Box(0, 1, (6,), dtype=np.float32), gym.spaces.Discrete(2), config.to_dict()
    )
    model = policy.model
    (opt,) = policy._optimizers
    weights = fixture / "weights.npz"
    if role == "torch":
        np.savez(weights, **{n: cpu(p) for n, p in model.state_dict().items()})
    with np.load(weights, allow_pickle=False) as f:
        model.load_state_dict({k: torch.tensor(f[k]) for k in f.files}, strict=True)
    params = dict(model.named_parameters())
    run["fixture"] = [sha(weights)]
    run["module"] = type(model).__name__
    run["parameters"] = list(params)
    require(len(params) > 4 and run["module"] == "TorchCentralizedCriticModel", "Critic model")
    for i in range(3):
        arrays.clear()
        obs = np.eye(6, dtype=np.float32)[[0, 1 + i % 2]]
        opp = np.eye(6, dtype=np.float32)[[3, 4 + i % 2]]
        acts = np.array([i % 2, 1], dtype=np.int64)
        opp_acts = np.array([1 - i % 2, 0], dtype=np.int64)
        batch = SampleBatch(
            {
                "obs": obs,
                "actions": acts,
                "rewards": np.array([0.0, 1.0 + i], dtype=np.float32),
                "terminateds": np.array([False, True]),
                "truncateds": np.zeros(2, dtype=bool),
            }
        )
        other = SampleBatch({"obs": opp, "actions": opp_acts})
        raw = policy.postprocess_trajectory(batch, {"other": ("pol2", None, other)})
        values = {
            k: torch.tensor(raw[k])
            for k in (
                "obs",
                "actions",
                "opponent_obs",
                "opponent_action",
                "advantages",
                "value_targets",
                "vf_preds",
            )
        }
        for k in ("obs", "opponent_obs"):
            values[k] = values[k].requires_grad_(True)
        values["action_dist_inputs"] = torch.zeros((2, 2), dtype=torch.float32)
        values["action_logp"] = torch.full((2,), -float(np.log(2)), dtype=torch.float32)
        for n, v in values.items():
            capture(("target/" if n in ("advantages", "value_targets", "vf_preds") else "batch/") + n, v)
        for n, p in params.items():
            capture("parameter/" + n, p)
        opt.zero_grad(set_to_none=True)
        train = SampleBatch(values)
        logits, _ = model(train)
        capture("logits", logits)
        loss = policy.loss(model, policy.dist_class, train)
        capture("value", policy._central_value_out)
        capture("loss", loss)
        loss.backward()
        for k in ("obs", "opponent_obs"):
            capture("input_grad/" + k, values[k].grad)
        inactive = []
        for n, p in params.items():
            if p.grad is None:
                inactive.append(n)
            else:
                capture("gradient/" + n, p.grad)
        require(run.setdefault("inactive", inactive) == inactive, "Gradient coverage")
        opt.step()
        for n, p in params.items():
            capture("updated/" + n, p)
        trace.append(dict(arrays))
