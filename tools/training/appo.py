"""Record the official APPO learning objective and three optimizer steps."""

import runpy

import numpy as np

from tools.fashion_parity import require, sha


def record(state):
    import ray
    import torch

    device = state.device
    role = state.role
    gpu = state.gpu
    script = state.script
    fixture = state.fixture
    run = state.run
    trace = state.trace
    arrays = state.arrays
    cpu = state.cpu
    capture = state.capture

    from types import SimpleNamespace

    import gymnasium as gym
    from ray.rllib.core.rl_module.apis import TARGET_NETWORK_ACTION_DIST_INPUTS
    from ray.rllib.examples.algorithms.classes.appo_w_shared_data_actor import (
        SharedDataActor,
    )

    ns = runpy.run_path(str(script))
    torch.manual_seed(2026)
    np.random.seed(2026)
    ray.init(address="local", num_cpus=4, num_gpus=gpu, include_dashboard=False)
    env = gym.make("CartPole-v1")
    actor = SharedDataActor.remote()
    mid = "default_policy"
    try:
        c = (
            ns["APPOConfig"](algo_class=ns["APPOWithSharedDataActor"])
            .environment("CartPole-v1")
            .framework("torch")
        )
        c.env_runners(num_env_runners=0, rollout_fragment_length=64)
        c.learners(num_learners=0, num_gpus_per_learner=gpu)
        c.training(train_batch_size_per_learner=64)
        learner = c.build_learner(env=env)
        m = learner.module[mid].unwrapped()
        ((_, opt),) = learner.get_optimizers_for_module(mid)
        weights = fixture / "weights.npz"
        if role == "torch":
            np.savez(weights, **{n: cpu(v) for n, v in m.state_dict().items()})
        with np.load(weights, allow_pickle=False) as f:
            m.load_state_dict({k: torch.tensor(f[k], device=device) for k in f.files}, strict=True)
        for current, target in m.get_target_network_pairs():
            target.load_state_dict(current.state_dict(), strict=True)
        run["fixture"] = [sha(weights)]
        run["stages"] = ["shared_rewards", "APPO"]
        run["module"] = type(m).__name__
        pars = {k: v for k, v in m.named_parameters() if v.requires_grad}
        run["parameters"] = list(pars)
        rng = np.random.default_rng(2026)
        raw = rng.standard_normal((64, 4)).astype(np.float32) * 0.1
        actions = (raw[:, 2] > 0).astype(np.int64)
        for i in range(3):
            arrays.clear()
            worker = SimpleNamespace(worker_index=2, _shared_data_actor=actor)
            ep = ns["SingleAgentEpisode"]()
            ep.add_env_reset(observation=raw[0])
            for j in range(63):
                ep.add_env_step(observation=raw[j + 1], action=int(actions[j]), reward=1.0)
                ns["on_episode_step"](episode=ep, env_runner=worker)
            ns["on_sample_end"](samples=[ep], env_runner=worker)
            key = ep.custom_data[ns["UNIQUE_EPISODE_CHUNK_KEY"]]
            require(ray.get(actor.get.remote(key)) == [2.0] * 63, "Shared rewards")
            ep.add_env_step(observation=raw[-1], action=int(actions[-1]), reward=0.0, terminated=True)
            connector = ns["ManipulatedRewardConnector"]()
            connector._shared_data_actor = actor
            decoded = connector(episodes=[ep], batch={}, metrics=None)
            entries = decoded["rewards"]
            require(len(entries) == 1 and ray.get(actor.get.remote(key)) is None, "Shared actor dequeue")
            rewards = np.asarray(next(iter(entries.values())), dtype=np.float32).reshape(-1)
            require(np.array_equal(rewards, [2.0] * 63 + [0.0]), "Connector output " + str(rewards.shape))
            run.setdefault("dequeued", []).append(63)
            x = torch.tensor(raw, device=device, requires_grad=True)
            batch = {
                "obs": x,
                "actions": torch.tensor(actions, device=device),
                "rewards": torch.tensor(rewards, device=device),
                "action_logp": torch.full((64,), -float(np.log(2)), device=device),
                "loss_mask": torch.tensor(np.arange(64) < 63, device=device),
                "terminateds": torch.tensor(np.arange(64) >= 62, device=device),
            }
            for k, v in batch.items():
                capture("batch/" + k, v)
            for k, v in pars.items():
                capture("parameter/" + k, v)
            opt.zero_grad(set_to_none=True)
            out = m.forward_train(batch)
            capture("logits", out["action_dist_inputs"])
            capture("target_logits", m.forward_target(batch)[TARGET_NETWORK_ACTION_DIST_INPUTS])
            capture("values", m.compute_values(batch, embeddings=out.get("embeddings")))
            capture(
                "logp",
                m.get_train_action_dist_cls().from_logits(out["action_dist_inputs"]).logp(batch["actions"]),
            )
            loss = learner.compute_loss_for_module(module_id=mid, config=c, batch=batch, fwd_out=out)
            capture("loss", loss)
            loss.backward()
            capture("input_grad/obs", x.grad)
            for k, v in pars.items():
                capture("gradient/" + k, v.grad)
            opt.step()
            for k, v in pars.items():
                capture("updated/" + k, v)
            trace.append(dict(arrays))
    finally:
        env.close()
        ray.shutdown()
