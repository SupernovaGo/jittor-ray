"""Record the official BC_PPO learning objective and three optimizer steps."""

import runpy
from unittest.mock import patch

import numpy as np

from tools.fashion_parity import require, sha


def record(state):
    import torch

    generate = state.generate
    script = state.script
    result = state.result
    fixture = state.fixture
    run = state.run
    trace = state.trace
    arrays = state.arrays
    cpu = state.cpu
    capture = state.capture
    double = state.double

    from contextlib import ExitStack

    import gymnasium as gym
    from ray.rllib.core.models import configs

    from jittor_ray.rllib import torch_model_config

    torch.manual_seed(2026)
    np.random.seed(2026)
    env = gym.make("CartPole-v1")
    mid = "default_policy"
    weights = fixture / "weights.npz"
    with ExitStack() as stack:
        for cls in (configs.MLPEncoderConfig, configs.MLPHeadConfig):

            def explicit(*args, fn=cls, **kwargs):
                return fn(*args, **torch_model_config(kwargs))

            stack.enter_context(patch.object(configs, cls.__name__, explicit))
        ns = runpy.run_path(str(script))
    run["module"] = ["MyBCModel", "MyPPOModel"]
    run["rates"] = [0.0008, 0.00002]
    run["parameters"] = []
    run["stages"] = []
    rng = np.random.default_rng(2026)
    obs = rng.standard_normal((64, 4)).astype(np.float32) * 0.25
    act = (obs[:, 2] + obs[:, 3] > 0).astype(np.int64)
    src = {}
    for stage, cls, modelname, rate in zip(
        ("bc", "ppo"), ("BCConfig", "PPOConfig"), run["module"], run["rates"]
    ):
        cfg = (
            ns[cls]()
            .framework("torch")
            .environment("CartPole-v1")
            .learners(num_learners=0, num_gpus_per_learner=0)
        )
        cfg.training(lr=rate, **({"vf_loss_coeff": 0.01, "num_epochs": 6} if stage == "ppo" else {}))
        cfg.rl_module(rl_module_spec=ns["RLModuleSpec"](module_class=ns[modelname]))
        if double:

            class DoubleLearner(cfg.learner_class):
                def configure_optimizers_for_module(self, module_id, config=None):
                    self.module[module_id].unwrapped().double()
                    return super().configure_optimizers_for_module(module_id=module_id, config=config)

            cfg.training(learner_class=DoubleLearner)
        learner = cfg.build_learner(env=env)
        module = learner.module[mid].unwrapped()
        ((_, opt),) = learner.get_optimizers_for_module(mid)
        params = dict(module.named_parameters())
        require(
            type(module).__name__ == modelname and opt.param_groups[0]["lr"] == rate, "Training configuration"
        )
        run["stages"].append(type(learner).__name__)
        if stage == "bc":
            if generate:
                np.savez(weights, **{n: cpu(p).astype(np.float32) for n, p in module.state_dict().items()})
            with np.load(weights, allow_pickle=False) as f:
                module.load_state_dict({k: torch.tensor(f[k]) for k in f.files}, strict=True)
            run["fixture"] = [sha(weights)]
        else:
            module.restore_from_path(str(result / "bc"))
            require(
                set(src) < set(params)
                and all(
                    np.array_equal(cpu(params[n]), v.astype(np.float32).astype(np.float64))
                    and np.allclose(cpu(params[n]), v, atol=1e-6, rtol=1e-5)
                    for n, v in src.items()
                ),
                "Checkpoint transfer",
            )
            require(
                all(n.startswith("_vf.") and not np.any(cpu(params[n])) for n in set(params) - set(src)),
                "New value head",
            )
            run["restored"] = len(src)
            run["restore_max_abs"] = [max(float(np.max(np.abs(cpu(params[n]) - v))) for n, v in src.items())]
        run["parameters"].extend(stage + "/" + n for n in params)
        for i in range(3):
            arrays.clear()
            x = torch.tensor(obs, dtype=torch.float64 if double else torch.float32, requires_grad=True)
            batch = {"obs": x, "actions": torch.tensor(act)}
            if stage == "ppo":
                batch.update(
                    action_dist_inputs=torch.zeros((64, 2), dtype=torch.float64 if double else torch.float32),
                    action_logp=torch.full(
                        (64,), -float(np.log(2)), dtype=torch.float64 if double else torch.float32
                    ),
                    advantages=torch.tensor(
                        obs[:, 0] + 0.5, dtype=torch.float64 if double else torch.float32
                    ),
                    value_targets=torch.tensor(
                        obs[:, 1] + 0.25, dtype=torch.float64 if double else torch.float32
                    ),
                )
            for k, v in batch.items():
                capture("batch/" + stage + "/" + k, v)
            for k, v in params.items():
                capture("parameter/" + stage + "/" + k, v)
            opt.zero_grad(set_to_none=True)
            out = module.forward_train(batch)
            logits = out["action_dist_inputs"]
            capture("logits/" + stage, logits)
            dist = module.get_train_action_dist_cls().from_logits(logits)
            capture("logp/" + stage, dist.logp(batch["actions"]))
            if stage == "ppo":
                capture("value/ppo", out["vf_preds"])
            loss = learner.compute_loss_for_module(module_id=mid, config=cfg, batch=batch, fwd_out=out)
            capture("loss/" + stage, loss)
            loss.backward()
            capture("input_grad/" + stage, x.grad)
            for k, v in params.items():
                capture("gradient/" + stage + "/" + k, v.grad)
            opt.step()
            for k, v in params.items():
                capture("updated/" + stage + "/" + k, v)
            if stage == "bc":
                trace.append(dict(arrays))
            else:
                trace[i].update(arrays)
        if stage == "bc":
            src = {k: cpu(p) for k, p in params.items()}
            module.save_to_path(str(result / "bc"))
    env.close()
