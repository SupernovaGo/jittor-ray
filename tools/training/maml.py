"""Record the official MAML learning objective and three optimizer steps."""

import contextlib
import sys
from unittest.mock import patch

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
    input_vars = state.input_vars
    cpu = state.cpu
    capture = state.capture

    import ast

    sys.argv = [str(script), "--seed=2026", "--no-plot", "--stop-iters=3"]
    tree = ast.parse(script.read_text())
    main = next(n for n in tree.body if isinstance(n, ast.If) and "__name__" in ast.unparse(n.test))
    main.body = main.body[: next(i for i, n in enumerate(main.body) if isinstance(n, ast.For))]
    ns = {"__name__": "__main__", "__file__": str(script)}
    exec(compile(tree, str(script), "exec"), ns)
    meta = ns["meta_learner"]
    key = ns["DEFAULT_MODULE_ID"]
    module = meta.module[key]
    fixture_weights = fixture / "weights.npz"
    if role == "torch":
        np.savez(fixture_weights, **{n: cpu(p) for n, p in module.state_dict().items()})
    with np.load(fixture_weights, allow_pickle=False) as f:
        module.load_state_dict({k: torch.tensor(f[k]) for k in f.files}, strict=True)
    params = dict(module.named_parameters())
    run["parameters"] = list(params)
    run["module"] = type(module).__name__
    run["fixture"] = [sha(fixture_weights)]
    require(len(params) == 6, "MAML model shape")
    with contextlib.ExitStack() as stack:
        for prefix, cls in [
            ("inner", ns["MAMLTorchDifferentiableLearner"]),
            ("outer", ns["MAMLTorchMetaLearner"]),
        ]:

            def forward(self, params, batch, *args, tag=prefix, fn=cls._make_functional_call, **kw):
                x = batch[key]["obs"].detach().requires_grad_(True)
                batch[key]["obs"] = x
                input_vars[tag] = x
                capture("batch/" + tag, x)
                capture("batch/" + tag + "_target", batch[key]["y"])
                if tag == "outer":
                    for n, v in params[key].items():
                        capture("adapted/" + n, v)
                output = fn(self, params, batch, *args, **kw)
                capture("output/" + tag, output[key]["y_pred"])
                return output

            def losses(self, *args, tag=prefix, fn=cls.compute_loss_for_module, **kw):
                value = fn(self, *args, **kw)
                capture("loss/" + tag, value)
                return value

            stack.enter_context(patch.object(cls, "_make_functional_call", forward))
            stack.enter_context(patch.object(cls, "compute_loss_for_module", losses))
        cls = ns["MAMLTorchDifferentiableLearner"]
        apply = cls.apply_gradients

        def update(self, gradients, params):
            for n, g in gradients[key].items():
                capture("inner_grad/" + n, g)
            return apply(self, gradients, params)

        stack.enter_context(patch.object(cls, "apply_gradients", update))
        outer = meta.compute_gradients

        def gradients(*args, **kw):
            g = outer(*args, **kw)
            for n, v in params.items():
                capture("gradient/" + n, v.grad)
            for tag, x in input_vars.items():
                capture("input_grad/" + tag, x.grad)
            return g

        stack.enter_context(patch.object(meta, "compute_gradients", gradients))
        for i in range(3):
            arrays.clear()
            input_vars.clear()
            for n, v in params.items():
                capture("parameter/" + n, v)
            meta_data, task_data = ns["sample_task"](5, noise_std=0.0, training_data=True)
            meta.update(training_data=meta_data, num_epochs=1, others_training_data=[task_data])
            for n, v in params.items():
                capture("updated/" + n, v)
            trace.append(dict(arrays))
