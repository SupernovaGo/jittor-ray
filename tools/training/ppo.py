"""Observe the official PPO or VPG learner with a single native experience fixture."""

import contextlib
import json
import runpy
import sys
from unittest.mock import patch

import numpy as np

from tools.fashion_parity import require, sha

from .layers import explicit_layer_names


def record(state):
    import ray
    import torch

    case = state.case
    generate = state.generate
    role = state.role
    gpu = state.gpu
    script = state.script
    result = state.result
    fixture = state.fixture
    spec = state.spec
    run = state.run
    trace = state.trace
    arrays = state.arrays
    source_arrays = state.source_arrays
    input_vars = state.input_vars
    batch_file = state.batch_file
    tensor_file = state.tensor_file
    cpu = state.cpu
    capture = state.capture
    encode = state.encode
    decode = state.decode
    size = state.size
    double = state.double
    vpg = spec["algo"] == "vpg"
    iterations = spec["algo"] in ("ppo_iterations", "vpg")
    curiosity = case in ("count_based_curiosity", "euclidian_distance_based_curiosity")

    def prepare(module, raw):
        columns = (
            "obs",
            "actions",
            "rewards",
            "terminateds",
            "truncateds",
            "action_logp",
            "action_dist_inputs",
            "advantages",
            "value_targets",
            "state_in",
            "seq_lens",
            "loss_mask",
            "action_mask",
            "weights_seq_no",
        )
        if vpg:
            columns = (*columns, "returns_to_go")
        if generate:
            selected = {k: raw[k] for k in columns if k in raw}
            expected = (
                {"obs", "actions", "rewards", "returns_to_go"}
                if vpg
                else {"obs", "actions", "action_logp", "action_dist_inputs", "advantages", "value_targets"}
            )
            require(expected <= set(selected), "Incomplete sample " + str(list(raw.keys())))
            tree = encode(selected)
            for name, v in module.state_dict().items():
                source_arrays["w." + name] = cpu(v)
            batch_file.write_text(json.dumps(tree))
            np.savez(tensor_file, **source_arrays)
        else:
            with np.load(tensor_file, allow_pickle=False) as data:
                source_arrays.update({k: data[k] for k in data})
            tree = json.loads(batch_file.read_bytes())
        if curiosity:
            for key in ("obs", "actions", "rewards"):
                idx = tree[1][key][1]
                require(np.array_equal(cpu(raw[key]), source_arrays[idx]), "Reward batch differs: " + key)
        if double:
            for key, v in source_arrays.items():
                if v.dtype.kind == "f":
                    source_arrays[key] = v.astype(np.float64)
        run["fixture"] = [sha(batch_file), sha(tensor_file)]
        state = module.state_dict()
        require(set(state) == {n[2:] for n in source_arrays if n.startswith("w.")}, "State keys")
        module.load_state_dict(
            {n: torch.tensor(source_arrays["w." + n], device=v.device) for n, v in state.items()}, strict=True
        )
        for n, v in module.state_dict().items():
            require(np.array_equal(cpu(v), source_arrays["w." + n]), "Initial mismatch " + n)
        run["parameters"] = [n for n, v in module.named_parameters() if v.requires_grad]
        require(run["parameters"], "No trainable parameters")
        run["module"] = type(module).__name__
        return tree

    def measured(parent):
        class Observer(parent):
            if double:

                def build(self):
                    import tree
                    from ray.rllib.connectors.connector_v2 import ConnectorV2
                    from ray.rllib.connectors.learner import GeneralAdvantageEstimation

                    class LearnerPrecision(ConnectorV2):
                        def __call__(self, *, batch, **kwargs):
                            def cast(x):
                                if torch.is_tensor(x) and x.dtype == torch.float32:
                                    return x.double()
                                return x

                            return tree.map_structure(cast, batch)

                    super().build()
                    self._learner_connector.insert_before(GeneralAdvantageEstimation, LearnerPrecision())

                def configure_optimizers_for_module(self, module_id, config=None):
                    model = self._module[module_id].unwrapped()
                    model.double()
                    require(
                        all(str(v.dtype).split(".")[-1] == "float64" for v in model.parameters()),
                        "Learner double conversion",
                    )
                    result = super().configure_optimizers_for_module(module_id=module_id, config=config)
                    for _, opt in self.get_optimizers_for_module(module_id):
                        require(all(g["eps"] == 1e-8 for g in opt.param_groups), "Unexpected Adam epsilon")
                    return result

            if curiosity:

                def update(self, *, training_data, **kw):
                    from ray import cloudpickle
                    from ray.rllib.env.single_agent_episode import SingleAgentEpisode
                    from ray.rllib.examples.connectors.classes.count_based_curiosity import (
                        CountBasedCuriosity,
                    )
                    from ray.rllib.examples.connectors.classes.euclidian_distance_based_curiosity import (
                        EuclidianDistanceBasedCuriosity,
                    )

                    path = fixture / "episodes.pkl"
                    if generate:
                        states = [ep.get_state() for ep in training_data.episodes]
                        path.write_bytes(cloudpickle.dumps(states))
                    elif (
                        role != "torch"
                        and sha(path) != json.loads((fixture / "run.json").read_bytes())["episodes_sha"]
                    ):
                        raise ValueError("Experience changed")
                    run["episodes_sha"] = sha(path)
                    training_data.episodes = [
                        SingleAgentEpisode.from_state(st) for st in cloudpickle.loads(path.read_bytes())
                    ]
                    cls = (
                        CountBasedCuriosity
                        if case == "count_based_curiosity"
                        else EuclidianDistanceBasedCuriosity
                    )
                    original = cls.__call__

                    def measure(connector, *args, **kwargs):
                        episodes = kwargs["episodes"]
                        obs = [np.asarray(e.get_observations(slice(None, -1))).copy() for e in episodes]
                        before = [np.asarray(e.get_rewards(), dtype=np.float64).copy() for e in episodes]
                        answer = original(connector, *args, **kwargs)
                        after = [np.asarray(e.get_rewards(), dtype=np.float64).copy() for e in episodes]
                        require(len(before) >= 2, "Need more than one episode")
                        record = []
                        seen = {}
                        buffer = []
                        for x, r, y in zip(obs, before, after):
                            require(len(x) == len(r) == len(y) and len(r) > 0, "Reward count")
                            if case == "count_based_curiosity":
                                bonus = []
                                for v in x:
                                    key = tuple(v)
                                    seen[key] = seen.get(key, 0) + 1
                                    bonus.append(1.0 / seen[key])
                            else:
                                bonus = np.zeros(len(x))
                                if buffer:
                                    distance = np.linalg.norm(
                                        x[:, None, :] - np.asarray(buffer)[None, :, :], axis=-1
                                    )
                                    bonus = np.min(distance, axis=1)
                                buffer.append(x[int(np.argmax(bonus))])
                                buffer = buffer[-connector.obs_buffer.maxlen :]
                            require(
                                np.allclose(
                                    r + connector.intrinsic_reward_coeff * np.asarray(bonus),
                                    y,
                                    atol=1e-6,
                                    rtol=1e-5,
                                ),
                                "Reward calculation",
                            )
                            record.append([x.tolist(), r.tolist(), y.tolist()])
                        require(any(np.any(a != b) for a, b in zip(before, after)), "No reward change")
                        require("bonus" not in run, "Additional reward pass")
                        run["bonus"] = record
                        return answer

                    with patch.object(cls, "__call__", measure):
                        return super().update(training_data=training_data, **kw)

            def compute_losses(self, *, fwd_out, batch, **kw):
                if len(trace) == 3:
                    return super().compute_losses(fwd_out=fwd_out, batch=batch, **kw)
                k = self.key
                out = fwd_out[k]
                capture("logits", out["action_dist_inputs"])
                for name in ("state_out", "action_logp"):
                    if name in out:
                        capture(name, out[name])
                module = self.module[k].unwrapped()
                dist = module.get_train_action_dist_cls().from_logits(out["action_dist_inputs"])
                capture("logp", dist.logp(batch[k]["actions"]))
                if vpg:
                    losses = super().compute_losses(fwd_out=fwd_out, batch=batch, **kw)
                    capture("loss", losses[k])
                    return losses
                original = module.compute_values

                def observed(*args, **kwargs):
                    value = original(*args, **kwargs)
                    capture("value", value)
                    return value

                with contextlib.ExitStack() as scope:
                    scope.enter_context(patch.object(module, "compute_values", observed))
                    if case == "ppo_with_custom_loss_fn":
                        from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import (
                            PPOTorchLearner,
                        )

                        base_loss = PPOTorchLearner.compute_loss_for_module

                        def measure_base(*args, **kwargs):
                            value = base_loss(*args, **kwargs)
                            capture("ppo_base", value)
                            return value

                        scope.enter_context(
                            patch.object(PPOTorchLearner, "compute_loss_for_module", measure_base)
                        )
                    losses = super().compute_losses(fwd_out=fwd_out, batch=batch, **kw)
                if case == "ppo_with_custom_loss_fn":
                    average = torch.stack([w.mean() for w in module.parameters()]).mean()
                    capture("regularizer", average * self.config.learner_config_dict["regularizer_coeff"])
                capture("loss", losses[k])
                for metric in ("vf_loss", "policy_loss", "entropy"):
                    v = self.metrics.peek((k, metric))
                    if torch.is_tensor(v):
                        capture("metric/" + metric, v)
                    else:
                        arrays["metric/" + metric] = np.asarray(v, dtype=np.float32)
                return losses

            def compute_gradients(self, *args, **kwargs):
                grads = super().compute_gradients(*args, **kwargs)
                if len(trace) == 3:
                    return grads
                model = self.module[self.key].unwrapped()
                for name, v in model.named_parameters():
                    if name in run["parameters"]:
                        capture("gradient/" + name, v.grad)
                for name, v in input_vars.items():
                    capture("input_grad" + name, v.grad)
                    require(np.array_equal(cpu(v), arrays["batch" + name]), "Input mutated")
                return grads

            def _update(self, batch, **kw):
                if (case == "custom_experiment" or not iterations) and len(trace) == 3:
                    return super()._update(batch, **kw)
                require(len(trace) < 3, "Additional update")
                (self.key,) = list(batch)
                module = self.module[self.key].unwrapped()
                if not trace:
                    self.tree = prepare(module, batch[self.key])
                    run["learner"] = parent.__name__
                    run["rates"] = []
                if case == "custom_experiment" and not hasattr(self, "tree"):
                    self.tree = json.loads(batch_file.read_bytes())
                run["learner_device"] = str(self._device)
                for _ in range(1 if iterations else 3):
                    arrays.clear()
                    input_vars.clear()
                    sample = decode(self.tree, "", self._device)
                    require(input_vars, "Missing differentiable observations")
                    for n, v in module.named_parameters():
                        if n in run["parameters"]:
                            capture("parameter/" + n, v)
                    named = {id(v): n for n, v in module.named_parameters() if v.requires_grad}
                    groups = {}
                    rates = {}
                    for opt_name, opt in self.get_optimizers_for_module(self.key):
                        (group,) = opt.param_groups
                        groups[opt_name] = sorted(named[id(p)] for p in group["params"])
                        rates[opt_name] = float(group["lr"])
                    require(groups == run.setdefault("groups", groups), "Optimizer groups changed")
                    run["rates"].append(rates)
                    with contextlib.ExitStack() as stack:
                        if case == "autoregressive_actions":
                            from ray.rllib.models.torch.torch_distributions import (
                                TorchCategorical,
                                TorchDiagGaussian,
                            )

                            # Condition the policy on the same recorded actions for both backends.
                            stack.enter_context(
                                patch.object(
                                    TorchCategorical, "sample", lambda *_a, **_kw: sample["actions"][0]
                                )
                            )
                            stack.enter_context(
                                patch.object(
                                    TorchDiagGaussian, "sample", lambda *_a, **_kw: sample["actions"][1]
                                )
                            )
                        output = super()._update({self.key: sample}, **kw)

                    for n, v in module.named_parameters():
                        if n in run["parameters"]:
                            capture("updated/" + n, v)
                    trace.append(dict(arrays))
                return output

        return Observer

    if case in (
        "checkpoint_by_custom_criteria",
        "migrate_modelv2_to_new_api_stack_by_config",
        "custom_evaluation",
        "evaluation_parallel_to_training",
        "custom_experiment",
        "fractional_gpus_per_learner",
        "crashing_and_stalling_env",
    ):
        from .iterations import record

        state.measured = measured
        return record(state)

    def selected(config, args, *a, logger=None, **kw):
        if vpg:
            require(config.learner_class.__name__ == "VPGTorchLearner", "VPG learner")
            config.framework("torch").env_runners(num_env_runners=0, num_envs_per_env_runner=1)
            config.learners(num_learners=0, num_gpus_per_learner=gpu)
            config.debugging(seed=None, log_level="ERROR")
            config.training(learner_class=measured(config.learner_class), num_episodes_per_train_batch=10)
        else:
            require(args.algo == "PPO", "Unexpected algorithm")
            num = 2 if case == "async_gym_env_vectorization" else 1
            config.framework("torch").env_runners(
                num_env_runners=0, num_envs_per_env_runner=num, rollout_fragment_length=size // num
            )
            config.learners(num_learners=0, num_gpus_per_learner=gpu)
            config.evaluation(
                evaluation_interval=None, evaluation_num_env_runners=0, evaluation_parallel_to_training=False
            )
            config.debugging(
                seed=spec["seed"] if gpu and size == 64 and not iterations else None,
                log_level="ERROR",
            )
            config.training(
                learner_class=measured(config.learner_class),
                train_batch_size_per_learner=size,
                num_epochs=1,
                minibatch_size=64 if size == 64 and not iterations else None,
            )
        import random

        random.seed(spec["seed"])
        np.random.seed(spec["seed"])
        torch.manual_seed(spec["seed"])
        algo = config.build_algo(logger_creator=lambda cfg: logger) if logger else config.build_algo()
        try:
            if iterations:
                for i in range(3):
                    stats = algo.train()
                    require(len(trace) == i + 1, f"Expected {i + 1} updates, observed {len(trace)}")
                    if case == "ppo_with_torch_lr_schedulers":
                        learner = algo.learner_group._learner
                        ((_, opt),) = learner.get_optimizers_for_module(learner.key)
                        run.setdefault("scheduled", []).append(float(opt.param_groups[0]["lr"]))
                    if case == "custom_metrics_in_algorithm_training_step":
                        from ray.rllib.utils.metrics import (
                            ENV_RUNNER_SAMPLING_TIMER,
                            LEARNER_UPDATE_TIMER,
                            TIMERS,
                        )

                        ratio = float(stats["ratio_time_sampling_over_learning"])
                        require(np.isfinite(ratio) and ratio > 0, "Training ratio")
                        clocks = stats[TIMERS]
                        a, b = float(clocks[ENV_RUNNER_SAMPLING_TIMER]), float(clocks[LEARNER_UPDATE_TIMER])
                        require(a > 0 and b > 0, "Incomplete timers")
                        if i == 0:
                            require(np.isclose(ratio, a / b, atol=1e-6, rtol=1e-5), "Invalid timing ratio")
                        run.setdefault("timers", []).append([a, b, ratio])
            else:
                runner = algo.env_runner_group.local_env_runner
                # Ray 2.48 passes this to Gymnasium on the initial reset. Its global
                # seed option also changes the backend deterministic algorithm policy.
                if runner._seed is None:
                    runner._seed = spec["seed"]
                if case == "async_gym_env_vectorization":
                    env = runner.env.unwrapped
                    require(
                        type(env).__name__ == "AsyncVectorEnv" and env.num_envs == 2,
                        "Missing async vectorization",
                    )
                    run["async_envs"] = env.num_envs
                if case == "curriculum_learning":
                    require(
                        type(algo.callbacks).__name__ == "EnvTaskCallback"
                        or any(type(cb).__name__ == "EnvTaskCallback" for cb in algo.callbacks),
                        "Curriculum callback",
                    )
                    before = algo._counters["current_env_task"]
                stats = algo.train()
                if case == "env_rendering_and_recording":
                    video = np.asarray(stats["env_runners"]["episode_videos_best"])
                    require(
                        video.ndim >= 4
                        and video.shape[-3] == 3
                        and sorted(video.shape[-2:]) == [64, 96]
                        and video.shape[-4] > 1
                        and video.max() > video.min(),
                        "Invalid recorded video",
                    )
                    run["video_shape"] = list(video.shape)
                if case == "curriculum_learning":
                    score = float(stats["env_runners"]["episode_return_mean"])
                    after = algo._counters["current_env_task"]
                    require(
                        np.isfinite(score)
                        and before == 0
                        and after == int(score > args.upgrade_task_threshold),
                        "Curriculum rule",
                    )
                    run["curriculum"] = [before, score, args.upgrade_task_threshold, after]
            require(len(trace) == 3, "No complete learner trajectory")
            if vpg:
                return stats
        finally:
            algo.stop()

    class ProbeTuner:
        def __init__(self, trainable, *, param_space, run_config):
            self.config = param_space
            self.run_config = run_config

        def fit(self):
            import io
            from types import SimpleNamespace

            from ray.rllib.core import DEFAULT_MODULE_ID
            from ray.rllib.utils.metrics import (
                ENV_RUNNER_RESULTS,
                EPISODE_RETURN_MEAN,
                LEARNER_RESULTS,
            )

            if case == "custom_logger":
                logger_type = self.config.logger_config["type"]
                require(logger_type.__name__ == "MyPrintLogger", "Logger")
                logger = logger_type(self.config.to_dict(), str(result))
            selected(self.config, SimpleNamespace(algo="PPO"), logger=logger)
            if case == "custom_logger":
                for record in trace:
                    loss = float(record["metric/policy_loss"].item())
                    output = io.StringIO()
                    with contextlib.redirect_stdout(output):
                        logger.on_result(
                            {
                                ENV_RUNNER_RESULTS: {EPISODE_RETURN_MEAN: 42.0},
                                LEARNER_RESULTS: {DEFAULT_MODULE_ID: {"policy_loss": loss}},
                            }
                        )
                    require(
                        output.getvalue().strip() == f"ABC Avg-return: 42.0 pi-loss: {loss}", "Printed loss"
                    )

                run["tune_fields"] = ["ABC", "Avg-return", "pi-loss"]
            return []

    if case == "frame_stacking":
        import ale_py
        import gymnasium

        gymnasium.register_envs(ale_py)
    from ray.rllib.utils import test_utils

    sys.argv = [
        str(script),
        "--algo=PPO",
        "--enable-new-api-stack",
        "--framework=torch",
        "--no-tune",
        "--num-env-runners=0",
        "--num-learners=0",
        "--num-gpus-per-learner=" + str(gpu),
        "--stop-iters=1",
    ]
    if vpg:
        sys.argv.remove("--algo=PPO")
    if case == "env_rendering_and_recording":
        sys.argv.append("--env=CartPole-v1")
    ray.init(address="local", num_cpus=6, num_gpus=gpu, include_dashboard=False)
    try:
        from ray import tune

        hook = (
            patch.object(tune, "Tuner", ProbeTuner)
            if case == "custom_logger"
            else patch.object(test_utils, "run_rllib_example_script_experiment", selected)
        )
        with hook, explicit_layer_names() as edits:
            runpy.run_path(str(script), run_name="__main__")
            run["explicit_layers"] = edits
    finally:
        ray.shutdown()
