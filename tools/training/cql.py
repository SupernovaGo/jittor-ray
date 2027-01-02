"""Record the official CQL learning objective and three optimizer steps."""

import runpy
from unittest.mock import patch

import numpy as np

from tools.fashion_parity import require, sha

from .layers import explicit_layer_names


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
    size = state.size

    import ast
    from contextlib import ExitStack

    import gymnasium as gym
    from ray.rllib.algorithms.cql.cql_torch_policy import CQLTorchPolicy, cql_loss
    from ray.rllib.policy.sample_batch import SampleBatch

    torch.manual_seed(2026)
    np.random.seed(2026)
    ns = runpy.run_path(str(script))
    assignment = next(
        x
        for x in ast.walk(ast.parse(script.read_text()))
        if isinstance(x, ast.Assign) and isinstance(x.targets[0], ast.Name) and x.targets[0].id == "config"
    )
    with explicit_layer_names() as edits:
        exec(compile(ast.Module([assignment], type_ignores=[]), str(script), "exec"), ns)
    config = ns["config"]
    run["explicit_layers"] = edits
    env = gym.make("Pendulum-v1")
    policy = CQLTorchPolicy(env.observation_space, env.action_space, config.to_dict())
    env.close()
    model = policy.model
    target = policy.target_models[model]
    weights = fixture / "weights.npz"
    if role == "torch":
        np.savez(weights, **{n: cpu(v) for n, v in model.state_dict().items()})
    with np.load(weights, allow_pickle=False) as f:
        model.load_state_dict({k: torch.tensor(f[k]) for k in f.files}, strict=True)
    policy.update_target(tau=1.0)
    run["fixture"] = [sha(weights)]
    run["stages"] = ["alpha", "actor", "q", "twin"]
    run["module"] = type(model).__name__
    params = {n: v for n, v in model.named_parameters() if v.requires_grad}
    ids = {id(v): n for n, v in params.items()}
    run["parameters"] = list(params)
    size = policy.config["train_batch_size"]
    require(size == 256 and policy.config["twin_q"] and not policy.config["lagrangian"], "CQL scope")
    rng = np.random.default_rng(2026)
    for i in range(3):
        arrays.clear()
        data = {
            "obs": rng.standard_normal((size, 3)) * 0.2,
            "new_obs": rng.standard_normal((size, 3)) * 0.2,
            "actions": rng.uniform(-0.85, 0.85, (size, 1)),
            "rewards": rng.uniform(-1.0, 0.0, size),
        }
        batch = {
            k: torch.tensor(v.astype(np.float32), requires_grad=k in ("obs", "actions"))
            for k, v in data.items()
        }
        batch["terminateds"] = torch.tensor(np.arange(size) % 23 == 0)
        for k, v in batch.items():
            capture("batch/" + k, v)
        for n, v in params.items():
            capture("parameter/" + n, v)
        for n, v in target.named_parameters():
            capture("target/" + n, v)
        calls = []

        def noise(dist, sample_shape=()):
            require(not sample_shape, "Sample shape")
            z = torch.tensor(rng.standard_normal(tuple(dist.loc.shape)).astype(np.float32))
            capture("batch/noise" + str(len(calls)), z)
            calls.append("normal")
            return dist.loc + dist.scale * z

        def uniform(t, low, high):
            z = torch.tensor(rng.uniform(low, high, tuple(t.shape)).astype(np.float32))
            calls.append("uniform")
            capture("batch/uniform", z)
            return t.copy_(z)

        with ExitStack() as stack:
            stack.enter_context(patch.object(torch.distributions.Normal, "rsample", noise))
            stack.enter_context(patch.object(type(torch.empty(1)), "uniform_", uniform))
            for opt in (policy.alpha_optim, policy.actor_optim, *policy.critic_optims):

                def log_step(*args, fn=opt.step, o=opt, **kw):
                    for g in o.param_groups:
                        for v in g["params"]:
                            name = ids[id(v)]
                            if v.grad is None:
                                require("._value_branch" in name, "Unexpected unused " + name)
                            else:
                                capture("gradient/" + name, v.grad)
                    return fn(*args, **kw)

                stack.enter_context(patch.object(opt, "step", log_step))
            losses = cql_loss(policy, model, policy.dist_class, SampleBatch(batch))
        require(calls == ["normal", "normal", "uniform", "normal", "normal"], "Randomness " + str(calls))
        for j, v in enumerate(losses):
            capture("loss/" + str(j), v)
        for k in ("q_t", "policy_t", "log_pis_t", "td_error", "cql_loss"):
            capture("output/" + k, model.tower_stats[k])
        for k in ("obs", "actions"):
            capture("input_grad/" + k, batch[k].grad)
        for n, v in params.items():
            capture("updated/" + n, v)
        unused = sorted(n for n in params if "gradient/" + n not in arrays)
        require(
            unused
            and all("._value_branch" in n for n in unused)
            and run.setdefault("inactive", unused) == unused,
            "Unused parameters " + str(unused),
        )
        policy.update_target(tau=0.005)
        for n, v in target.named_parameters():
            capture("target_after/" + n, v)
        trace.append(dict(arrays))
