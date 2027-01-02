"""Multi-agent and intrinsic reward learners, with separate checks per trainable policy."""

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
        "loss_mask",
        "weights_seq_no",
    )
    from .policies import TARGETS

    if case == "intrinsic_curiosity_model_based_curiosity":
        columns = ("new_obs", *columns)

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

            def update(self, *, training_data, **kw):
                if case == "intrinsic_curiosity_model_based_curiosity":
                    return super().update(training_data=training_data, **kw)
                mapping = {}
                for ep in training_data.episodes:
                    for aid, s in ep.agent_episodes.items():
                        if len(s):
                            a = ep.id_ + "/" + str(aid) if case == "self_play_with_open_spiel" else str(aid)
                            require(mapping.setdefault(a, s.module_id) == s.module_id, "Changed policy")
                require(len(mapping) >= 2, "No multi-agent rollout")
                run["agent_map"] = mapping
                return super().update(training_data=training_data, **kw)

            def compute_losses(self, *, fwd_out, batch, **kw):
                with contextlib.ExitStack() as stack:
                    for k, m in self.models.items():
                        if k == "_intrinsic_curiosity_model":
                            from ray.rllib.core import Columns

                            capture("intrinsic/" + k, fwd_out[k][Columns.INTRINSIC_REWARDS])
                            capture("phi/" + k, fwd_out[k]["phi"])
                            capture("next_phi/" + k, fwd_out[k]["next_phi"])
                            continue
                        z = fwd_out[k]["action_dist_inputs"]
                        capture("logits/" + k, z)
                        dist = m.get_train_action_dist_cls().from_logits(z)
                        capture("logp/" + k, dist.logp(batch[k]["actions"]))

                        def observed(*args, fn=m.compute_values, policy=k, **kwargs):
                            value = fn(*args, **kwargs)
                            capture("value/" + policy, value)
                            return value

                        stack.enter_context(patch.object(m, "compute_values", observed))
                    losses = super().compute_losses(fwd_out=fwd_out, batch=batch, **kw)
                require(set(losses) == set(self.models), "Loss policy set")
                for k, loss in losses.items():
                    capture("loss/" + k, loss)
                    for metric in (
                        ("forward_loss", "inverse_loss")
                        if k == "_intrinsic_curiosity_model"
                        else ("vf_loss", "policy_loss", "entropy")
                    ):
                        v = self.metrics.peek((k, metric))
                        if torch.is_tensor(v):
                            capture("metric/" + k + "/" + metric, v)
                        else:
                            arrays["metric/" + k + "/" + metric] = np.asarray(v, dtype=np.float32)
                return losses

            def compute_gradients(self, *args, **kw):
                grads = super().compute_gradients(*args, **kw)
                for k, m in self.models.items():
                    for n, v in m.named_parameters():
                        if v.requires_grad:
                            capture("gradient/" + k + "/" + n, v.grad)
                for name, v in input_vars.items():
                    capture("input_grad" + name, v.grad)
                    require(np.array_equal(cpu(v), arrays["batch" + name]), "Input mutated")
                return grads

            def _update(self, batch, **kw):
                require(not trace, "Unexpected extra update")
                self.models = {k: self.module[k].unwrapped() for k in sorted(batch)}
                require(set(self.models) == TARGETS[case], "Unexpected policy ids " + str(list(batch)))
                if case != "intrinsic_curiosity_model_based_curiosity":
                    require(
                        set(run["agent_map"].values())
                        == set(batch)
                        | (
                            {"random"}
                            if case in ("custom_heuristic_policy", "self_play_with_open_spiel")
                            else set()
                        ),
                        "Incomplete policy coverage",
                    )
                if case == "pretraining_single_agent_training_multi_agent":
                    with np.load(fixture / "pretrain.npz", allow_pickle=False) as pre:
                        loaded = dict(self.models["p0"].named_parameters())
                        require(
                            set(loaded) == set(pre.files)
                            and all(np.array_equal(cpu(v), pre[n]) for n, v in loaded.items()),
                            "Pretrained module restoration",
                        )
                        run["restored"] = len(loaded)
                run["learner_device"] = str(self._device)
                run["module"] = {k: type(v).__name__ for k, v in self.models.items()}
                run["parameters"] = [
                    k + "/" + n
                    for k, m in self.models.items()
                    for n, p in m.named_parameters()
                    if p.requires_grad
                ]
                run["rates"] = {}
                for k in self.models:
                    ((_, opt),) = self.get_optimizers_for_module(k)
                    run["rates"][k] = float(opt.param_groups[0]["lr"])
                if generate:
                    trees = {}
                    for k, m in self.models.items():
                        selected = {name: batch[k][name] for name in columns if name in batch[k]}
                        trees[k] = encode(selected)
                        for n, p in m.state_dict().items():
                            source_arrays["w/" + k + "/" + n] = cpu(p)
                    batch_file.write_text(json.dumps(trees))
                    np.savez(tensor_file, **source_arrays)
                else:
                    with np.load(tensor_file, allow_pickle=False) as data:
                        source_arrays.update({k: data[k] for k in data})
                    trees = json.loads(batch_file.read_bytes())
                if double:
                    for name, v in source_arrays.items():
                        if v.dtype.kind == "f":
                            source_arrays[name] = v.astype(np.float64)
                run["fixture"] = [sha(batch_file), sha(tensor_file)]
                require(set(trees) == set(batch), "Policies changed")
                for k, m in self.models.items():
                    saved = {
                        n.split("/", 2)[2]: v
                        for n, v in source_arrays.items()
                        if n.startswith("w/" + k + "/")
                    }
                    state = m.state_dict()
                    require(set(state) == set(saved), "State keys")
                    m.load_state_dict(
                        {n: torch.tensor(saved[n], device=p.device) for n, p in state.items()}, strict=True
                    )
                    for n, p in m.state_dict().items():
                        require(np.array_equal(cpu(p), saved[n]), "State mismatch " + n)
                if case == "intrinsic_curiosity_model_based_curiosity":
                    require(self.config.learner_config_dict["forward_loss_weight"] == 0.2, "Loss mix")
                    require(
                        self.config.learner_config_dict["intrinsic_reward_coeff"] == 0.05,
                        "Reward coefficient",
                    )
                for i in range(3):
                    arrays.clear()
                    input_vars.clear()
                    sample = {k: decode(tree, "/" + k, self._device) for k, tree in trees.items()}
                    for k, m in self.models.items():
                        for n, v in m.named_parameters():
                            if v.requires_grad:
                                capture("parameter/" + k + "/" + n, v)
                    out = super()._update(sample, **kw)
                    for k, m in self.models.items():
                        for n, v in m.named_parameters():
                            if v.requires_grad:
                                capture("updated/" + k + "/" + n, v)
                    trace.append(dict(arrays))
                return out

        return Observer

    def selected(config, args, *a, **kw):
        require(args.algo == "PPO", "Unexpected algorithm")
        config.framework("torch").env_runners(
            num_env_runners=0, num_envs_per_env_runner=1, rollout_fragment_length=size
        )
        config.learners(num_learners=0, num_gpus_per_learner=gpu)
        config.evaluation(
            evaluation_interval=None, evaluation_num_env_runners=0, evaluation_parallel_to_training=False
        )
        config.debugging(seed=None, log_level="ERROR")
        if case == "pretraining_single_agent_training_multi_agent" and args.num_agents == 0:
            from types import SimpleNamespace

            path = fixture / "pretrained"
            if role == "torch":
                config.training(train_batch_size_per_learner=64, num_epochs=1, minibatch_size=None)
                torch.manual_seed(2026)
                np.random.seed(2026)
                algo = config.build_algo()
                try:
                    algo.train()
                    pretrained = algo.learner_group._learner.module["default_policy"].unwrapped()
                    np.savez(
                        fixture / "pretrain.npz", **{n: cpu(v) for n, v in pretrained.named_parameters()}
                    )
                    algo.save_to_path(str(path))
                finally:
                    algo.stop()
            run["pretrain_digest"] = sha(fixture / "pretrain.npz")
            return SimpleNamespace(
                get_best_result=lambda: SimpleNamespace(checkpoint=SimpleNamespace(path=str(path)))
            )
        config.training(
            learner_class=measured(config.learner_class),
            train_batch_size_per_learner=size,
            num_epochs=1,
            minibatch_size=None,
        )
        import random

        random.seed(spec["seed"])
        np.random.seed(spec["seed"])
        torch.manual_seed(spec["seed"])
        algo = config.build_algo()
        try:
            algo.train()
            require(len(trace) == 3, "No complete learner trajectory")
        finally:
            algo.stop()

    class ProbeTuner:
        def __init__(self, trainable, *, param_space, run_config):
            self.config = param_space
            self.run_config = run_config

        def fit(self):
            from types import SimpleNamespace

            from ray.rllib.utils.metrics import ENV_RUNNER_RESULTS

            selected(self.config, SimpleNamespace(algo="PPO"))
            reporter = self.run_config.progress_reporter
            cols = reporter._metric_columns
            for i in (1, 2, 3):
                policy = f"policy{i}"
                require(
                    cols[f"{ENV_RUNNER_RESULTS}/module_episode_returns_mean/{policy}"] == "return " + policy,
                    "Reporter",
                )
                require(run["agent_map"][str(i - 1)] == policy, "Agent mapping")
            run["tune_fields"] = cols
            return []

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
    if case == "self_play_with_open_spiel":
        sys.argv += ["--num-episodes-human-play=0", "--env=connect_four"]
    if case not in (
        "intrinsic_curiosity_model_based_curiosity",
        "hierarchical_training",
        "self_play_with_open_spiel",
    ):
        sys.argv.append("--num-agents=2")
    ray.init(address="local", num_cpus=6, num_gpus=gpu, include_dashboard=False)
    try:
        from ray import tune

        hook = (
            patch.object(tune, "Tuner", ProbeTuner)
            if case == "custom_progress_reporter"
            else patch.object(test_utils, "run_rllib_example_script_experiment", selected)
        )
        with hook, explicit_layer_names() as edits:
            runpy.run_path(str(script), run_name="__main__")
            run["explicit_layers"] = edits
    finally:
        ray.shutdown()
