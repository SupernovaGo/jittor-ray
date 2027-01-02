"""Checkpoint, evaluation, fractional resources and environment restart paths."""

import runpy
import sys
from unittest.mock import patch

import numpy as np

from tools.fashion_parity import require

from .layers import explicit_layer_names


def episode_metrics(m):
    record = {"env_runners/num_episodes": m["num_episodes"]}
    # Short fragments may end before the first episode does.
    if "episode_return_mean" in m:
        record["env_runners/episode_return_mean"] = m["episode_return_mean"]
    else:
        require(m["num_episodes"] == 0, "Completed episodes without returns")
    return record


def record(state):
    import ray
    import torch

    case = state.case
    backend = state.backend
    gpu = state.gpu
    script = state.script
    result = state.result
    spec = state.spec
    run = state.run
    trace = state.trace
    cpu = state.cpu
    measured = state.measured

    def trained(algo):
        l = algo.learner_group._learner
        return l.module["default_policy"].unwrapped()

    def snapshot(algo):
        return {n: cpu(p) for n, p in trained(algo).named_parameters()}

    def verify_restore(algo, saved):
        restored = snapshot(algo)
        require(saved.keys() == restored.keys(), "Checkpoint keys")
        for k, v in saved.items():
            actual = restored[k]
            expected = v.astype(np.float32).astype(v.dtype)
            require(actual.dtype == v.dtype and np.array_equal(actual, expected), "Ray FP32 round-trip " + k)
            require(np.allclose(actual, v, atol=1e-6, rtol=1e-5), "Checkpoint outside target tolerance " + k)
        run.setdefault("restore_max_abs", []).append(
            max(float(np.max(np.abs(restored[k] - v))) for k, v in saved.items())
        )
        run.setdefault("restored", []).append(len(restored))

    def configure(config):
        config.framework("torch").env_runners(
            num_env_runners=0, num_envs_per_env_runner=1, rollout_fragment_length=64
        )
        config.learners(num_learners=0, num_gpus_per_learner=0)
        config.debugging(seed=None, log_level="ERROR")
        config.training(
            learner_class=measured(config.learner_class),
            train_batch_size_per_learner=64,
            num_epochs=1,
            minibatch_size=None,
        )
        import random

        random.seed(2026)
        torch.manual_seed(2026)
        np.random.seed(2026)

    def selected(config, args, *a, **kw):
        from ray import tune

        require(
            case == "checkpoint_by_custom_criteria"
            and args.checkpoint_freq == 1
            and 0.001 in config.lr["grid_search"],
            "Grid",
        )
        config.training(lr=0.001, train_batch_size=64)
        configure(config)
        algo = config.build_algo()
        metrics = []
        try:
            for i in range(3):
                res = algo.train()
                require(len(trace) == i + 1, "Expected single update")
                path = algo.save_to_path(str(result / f"step{i + 1}"))
                if i == 1:
                    saved = snapshot(algo)
                    checkpoint = path
                m = res["env_runners"]
                record = episode_metrics(m)
                for key in ["policy_loss", "vf_loss"]:
                    record["learners/default_policy/" + key] = float(trace[-1]["metric/" + key].item())
                metrics.append((record, path))
            algo.restore_from_path(checkpoint)
            verify_restore(algo, saved)
        finally:
            algo.stop()

        require(
            any(np.isfinite(row.get("env_runners/episode_return_mean", np.nan)) for row, _ in metrics),
            "Missing episode returns across the full trial",
        )

        def replay(config):
            for r, path in metrics:
                tune.report(r, checkpoint=tune.Checkpoint.from_directory(path))

        grid = tune.Tuner(
            replay,
            param_space={"lr": 0.001},
            run_config=tune.RunConfig(verbose=0, storage_path=str(result / "tune")),
        ).fit()
        require(
            len(grid) == 1 and not grid.errors and grid[0].checkpoint and len(grid[0].metrics_dataframe) == 3,
            "Tune checkpoint reports",
        )
        run["reports"] = len(metrics)
        return grid

    def experiment():
        from ray import tune
        from ray.rllib.algorithms.ppo import PPOConfig

        fn = runpy.run_path(str(script))["my_experiment"]
        config = PPOConfig()
        configure(config)
        built = []
        stored = []

        def build(c, *a, **kw):
            algo = c.build_algo()
            original_save = algo.save
            original_restore = algo.restore

            def save(*args, **kwargs):
                stored.append(snapshot(algo))
                return original_save(*args, **kwargs)

            def restore(*args, **kwargs):
                original_restore(*args, **kwargs)
                verify_restore(algo, stored[-1])

            algo.save = save
            algo.restore = restore
            built.append(algo)
            return algo

        def report(metrics, *args, **kw):
            run.setdefault("phases", []).append(metrics["phase"])
            if "eval_returns" in metrics:
                require(
                    len(metrics["eval_episode_lengths"]) == len(metrics["eval_returns"]) == 1,
                    "Evaluation summary",
                )
                require(metrics["eval_episode_lengths"] == metrics["eval_returns"], "CartPole reward")
                run["episodes"] = 1

        options = config.to_dict()
        options.update({"train-iterations": 2, "eval-episodes": 1})
        with patch.object(PPOConfig, "build", build), patch.object(tune, "report", report):
            try:
                fn(options)
                require(run["phases"] == [1, 1, 2, 2, 2] and len(run["restored"]) == 2, "Phase sequence")
            finally:
                if len(built) == 3:
                    built[-1].stop()

    def migration():
        import ast

        tree = ast.parse(script.read_text())
        main = next(n for n in tree.body if isinstance(n, ast.If) and "__name__" in ast.unparse(n.test))
        pre = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        assignments = [
            n
            for n in main.body
            if isinstance(n, ast.Assign) and n.targets[0].id in ("config_old_stack", "config_new_stack")
        ]
        ns = {}
        exec(compile(ast.Module(pre + assignments, type_ignores=[]), str(script), "exec"), ns)
        config = ns["config_new_stack"]
        configure(config)
        algo = config.build_algo()
        try:
            module = trained(algo)
            require(type(module).__name__ == "ModelV2ToRLModule" and module.is_stateful(), "Migration")
            names = set(id(p) for p in module._model_v2.parameters() if p.requires_grad)
            require(
                names == set(id(p) for p in module.parameters() if p.requires_grad) and names,
                "ModelV2 parameters",
            )
            run["legacy_parameters"] = len(names)
            for i in range(3):
                algo.train()
                require(len(trace) == i + 1, "Migration step count")
        finally:
            algo.stop()

    def probe(worker):
        import torch

        m = worker.module
        if not hasattr(m, "forward_inference") or hasattr(m, "keys"):
            m = m["default_policy"]
        shape = worker.env.single_observation_space.shape
        x = torch.zeros((2, *shape), dtype=torch.float32)
        with torch.no_grad():
            out = m.forward_inference({"obs": x})["action_dist_inputs"]
        candidate = hasattr(torch, "_torch_compat_install_context")
        fallback = None
        if candidate:
            import jittor

            fallback = int(jittor.core.backend_fallback_count())
        return (
            worker.worker_index,
            out.detach().cpu().numpy().copy(),
            {k: v.detach().cpu().numpy().copy() for k, v in m.named_parameters()},
            candidate,
            fallback,
        )

    def evaluation(algo, results, i):
        metrics = results["evaluation"]["env_runners"]
        require(metrics["num_env_steps_sampled"] > 0, "No evaluation samples")
        run.setdefault("eval_steps", []).append(int(metrics["num_env_steps_sampled"]))
        if case == "evaluation_parallel_to_training":
            run.setdefault("episode_counts", []).append(int(metrics["num_episodes"]))
            print("EVALUATION", i, metrics["num_episodes"], metrics["num_env_steps_sampled"])
            require(
                algo.config.evaluation_parallel_to_training and metrics["num_episodes"] > 0,
                "Parallel evaluation coverage",
            )
            if not i:
                return
        else:
            require(
                algo.config.custom_evaluation_function.__name__ == "custom_eval_function", "Lost custom eval"
            )
        group = algo.eval_env_runner_group
        probes = group.foreach_env_runner(probe, local_env_runner=False)
        require(len(probes) == 2, "Evaluation workers")
        step = i - 1 if case == "evaluation_parallel_to_training" else i
        for rank, logits, params, candidate, fb in sorted(probes, key=lambda p: p[0]):
            require(candidate == (backend == "jittor") and fb in (None, 0), "Evaluator runtime")
            require(params and logits.shape == (2, 2) and np.isfinite(logits).all(), "Eval policy")
            for name, v in params.items():
                require(
                    np.array_equal(v, trace[step]["updated/" + name]),
                    f"Eval policy lag {rank}, {step}, {name}",
                )
            run.setdefault("eval_logits", []).append([step, rank, logits.tolist()])

    def evaluate(config, args, *a, **kw):
        require(args.algo == "PPO", "Unexpected algorithm")
        config.framework("torch").env_runners(
            num_env_runners=0, num_envs_per_env_runner=1, rollout_fragment_length=64
        )
        if case == "fractional_gpus_per_learner":
            require(config.num_gpus_per_learner == 0.5 and config.num_learners == 0, "Fractional resources")
            resources = ray.get_runtime_context().get_assigned_resources()
            require(resources.get("GPU") == 0.5 and len(ray.get_gpu_ids()) == 1, "Fractional allocation")
            run["gpu_fraction"] = resources["GPU"]
            require(0.001 in config.lr["grid_search"], "Search space")
            config.training(lr=0.001)
        else:
            config.learners(num_learners=0, num_gpus_per_learner=gpu)
            config.evaluation(
                evaluation_interval=1,
                evaluation_num_env_runners=2,
                evaluation_duration=4,
                evaluation_duration_unit="episodes",
                evaluation_parallel_to_training=case == "evaluation_parallel_to_training",
            )
        config.debugging(seed=None, log_level="ERROR")
        config.training(
            learner_class=measured(config.learner_class),
            train_batch_size_per_learner=64,
            num_epochs=1,
            minibatch_size=None,
        )
        import random

        random.seed(spec["seed"])
        np.random.seed(spec["seed"])
        torch.manual_seed(spec["seed"])
        algo = config.build_algo()
        try:
            for i in range(3):
                results = algo.train()
                require(len(trace) == i + 1, f"Expected {i + 1} updates, observed {len(trace)}")
                if case in ("custom_evaluation", "evaluation_parallel_to_training"):
                    evaluation(algo, results, i)
        finally:
            algo.stop()

    def recover(config, args, *a, **kw):
        require(args.algo == "PPO", "Unexpected algorithm")
        config.framework("torch").env_runners(
            num_env_runners=0, num_envs_per_env_runner=1, rollout_fragment_length=64
        )
        config.learners(num_learners=0, num_gpus_per_learner=gpu)
        config.evaluation(
            evaluation_interval=None, evaluation_num_env_runners=0, evaluation_parallel_to_training=False
        )
        config.debugging(seed=None, log_level="ERROR")
        config.training(
            learner_class=measured(config.learner_class),
            train_batch_size_per_learner=64,
            num_epochs=1,
            minibatch_size=None,
        )
        import random

        random.seed(spec["seed"])
        np.random.seed(spec["seed"])
        torch.manual_seed(spec["seed"])
        config.env_config.update(
            crash_on_worker_indices=[0],
            p_crash=0.0,
            p_crash_reset=0.0,
            p_stall=0.0,
            p_stall_reset=0.0,
            crash_after_n_steps=3,
            init_time_s=0.0,
        )
        config.fault_tolerance(restart_failed_sub_environments=True)
        from ray.rllib.env.env_runner import ENV_STEP_FAILURE, EnvRunner
        from ray.rllib.examples.envs.classes.cartpole_crashing import CartPoleCrashing

        original = EnvRunner._try_env_step
        original_init = CartPoleCrashing.__init__
        run["restarts"] = 0

        def init_env(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            if run.get("injected"):
                self.crash_after_n_steps = None

        crash = CartPoleCrashing._should_crash

        def inject(self, *args, **kw):
            flag = crash(self, *args, **kw)
            if flag:
                require(not run.get("injected") and self.timesteps == 3, "Unexpected trigger")
                run["injected"] = 3
            return flag

        def monitored(self, *args, **kw):
            before = None
            if not run.get("injected"):
                before = {k: cpu(v) for k, v in self.module.named_parameters()}
            env = self.env
            res = original(self, *args, **kw)
            if isinstance(res, str) and res == ENV_STEP_FAILURE:
                require(run.get("injected") == 3 and self.env is not env and before, "Missing recovery")
                require(
                    all(np.array_equal(before[k], cpu(v)) for k, v in self.module.named_parameters()),
                    "Policy state changed",
                )
                run["restarts"] += 1
            return res

        with (
            patch.object(CartPoleCrashing, "__init__", init_env),
            patch.object(CartPoleCrashing, "_should_crash", inject),
            patch.object(EnvRunner, "_try_env_step", monitored),
        ):
            algo = config.build_algo()
            try:
                for i in range(3):
                    metrics = algo.train()
                    require(len(trace) == i + 1, "Recovery step")
                    require(metrics["env_runners"]["num_env_steps_sampled"] >= 64, "Short training batch")
                require(run["restarts"] == 1, "Expected one sub-environment restart")
            finally:
                algo.stop()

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
    if case == "fractional_gpus_per_learner":
        sys.argv = [
            a if not a.startswith("--num-gpus-per-learner=") else "--num-gpus-per-learner=0.5"
            for a in sys.argv
        ]
    elif case == "evaluation_parallel_to_training" or (case == "custom_evaluation" and not gpu):

        def worker_setup():
            import torch

            require(
                hasattr(torch, "_torch_compat_install_context") == (backend == "jittor"),
                "Wrong evaluator backend",
            )

        ray.init(
            address="local",
            num_cpus=6,
            num_gpus=gpu,
            include_dashboard=False,
            runtime_env={"worker_process_setup_hook": worker_setup},
        )
    else:
        ray.init(address="local", num_cpus=6, num_gpus=gpu, include_dashboard=False)
    handler = (
        recover
        if case == "crashing_and_stalling_env"
        else selected
        if case == "checkpoint_by_custom_criteria"
        else evaluate
    )
    try:
        with (
            patch.object(test_utils, "run_rllib_example_script_experiment", handler),
            explicit_layer_names() as edits,
        ):
            if case == "custom_experiment":
                experiment()
            elif case == "migrate_modelv2_to_new_api_stack_by_config":
                migration()
            else:
                runpy.run_path(str(script), run_name="__main__")
            run["explicit_layers"] = edits
    finally:
        if case != "fractional_gpus_per_learner":
            ray.shutdown()
