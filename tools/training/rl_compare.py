"""Gate first-step and three-step PPO replay separately."""

import json
import sys
from pathlib import Path

import numpy as np

from tools.fashion_parity import require, sha
from tools.runtime import lock

from .common import hashes, profile
from .objectives import CHECKS

ATOL, RTOL = 1e-6, 1e-5


def check_optim(x, data):
    task = x["spec"]["case"]
    groups = x["groups"]
    rates = x["rates"]
    require(len(rates) == 3 and all(set(row) == set(groups) for row in rates), "Optimizer steps")
    require(sorted(n for g in groups.values() for n in g) == sorted(x["parameters"]), "Parameter ownership")
    if task == "ppo_with_custom_loss_fn":
        require(
            x["learner"] == "PPOTorchLearnerWithWeightRegularizerLoss" and len(groups) == 1,
            "Regularizer learner",
        )
        for row, r in zip(data, rates):
            require(list(r.values()) == [0.01], "Learning rate")
            term = np.mean([row["parameter/" + n].astype(np.float64).mean() for n in x["parameters"]]) * 0.02
            require(np.allclose(row["regularizer"], term, rtol=RTOL, atol=ATOL), "Wrong regularizer")
            require(np.allclose(row["loss"], row["ppo_base"] + term, rtol=RTOL, atol=ATOL), "Wrong loss")
    elif task == "ppo_with_torch_lr_schedulers":
        require(len(groups) == 1 and len(x["scheduled"]) == 3, "Missing scheduler")
        schedule = [0.03 * 0.9 * 0.99**i for i in (1, 2, 3)]
        require(np.allclose(x["scheduled"], schedule, atol=1e-9, rtol=1e-9), "Incorrect scheduler")
        require(
            np.allclose(
                [next(iter(r.values())) for r in rates], [0.03] + schedule[:-1], atol=1e-9, rtol=1e-9
            ),
            "Incorrect step lr",
        )
    elif task == "separate_vf_lr_and_optimizer":
        require(x["learner"] == "PPOTorchLearnerWithSeparateVfOptimizer", "Value optimizer learner")
        require(all(r == {"optim_for_pi": 0.001, "optim_for_vf": 0.0005} for r in rates), "Separate rates")
        for group, prefixes in [
            ("optim_for_pi", ("pi.", "encoder.actor_encoder.")),
            ("optim_for_vf", ("vf.", "encoder.critic_encoder.")),
        ]:
            require(groups[group] and all(n.startswith(prefixes) for n in groups[group]), "Group mismatch")
            for row in data:
                require(
                    any(np.any(row["gradient/" + n]) for n in groups[group]), "Missing gradient for group"
                )
                require(
                    any(
                        not np.array_equal(row["parameter/" + n], row["updated/" + n]) for n in groups[group]
                    ),
                    "Missing update for group",
                )
    else:
        require(len(groups) == 1, "PPO optimizer count")
        if task in ("custom_evaluation", "evaluation_parallel_to_training"):
            require(
                len(x["eval_steps"]) == 3
                and len(x["eval_logits"]) == (6 if task == "custom_evaluation" else 4),
                "Eval data",
            )
        if task == "fractional_gpus_per_learner":
            require(x["gpu_fraction"] == 0.5 and x["learner_device"] in ("cuda", "cuda:0"), "Allocation")


def validate(x, data):
    cfg = x["spec"]
    want = "cuda:0" if cfg["device"] == "cuda" else "cpu"
    require(
        x["rank"] == 0 and x["hardware"] and x["node"] and x["learner_device"] in (want, cfg["device"]),
        "Learner identity",
    )
    require(bool(x["visible"]) == (want == "cuda:0") and "," not in x["visible"], "GPU assignment")
    require(set(x["placement"].values()) == {want}, "Wrong placement")
    require(len(data) == 3, "Step count")
    fixed = set(data[0])
    if cfg["algo"] == "vpg":
        require(
            {"logits", "logp", "loss", "batch/returns_to_go", "batch/rewards"} <= fixed, "Missing VPG columns"
        )
    else:
        require(
            {
                "logits",
                "value",
                "logp",
                "loss",
                "metric/policy_loss",
                "metric/vf_loss",
                "metric/entropy",
                "batch/advantages",
                "batch/value_targets",
                "batch/action_logp",
                "batch/action_dist_inputs",
            }
            <= fixed,
            "Missing PPO columns",
        )
    require(any(k.startswith("batch/actions") for k in fixed), "Missing actions")
    require(
        fixed - set(x["placement"]) <= {"metric/policy_loss", "metric/vf_loss", "metric/entropy"},
        "Missing placement",
    )
    require(any(k.startswith("input_grad/obs") for k in fixed), "Missing input gradient")
    if cfg["case"] in (
        "custom_lstm_rl_module",
        "single_agent_observation_preprocessor",
        "prev_actions_prev_rewards",
    ):
        require(
            any(k.startswith("state_out/") for k in fixed)
            and any(k.startswith("input_grad/state_in") for k in fixed),
            "Recurrent coverage",
        )
    names = set(x["parameters"])
    require(
        names
        and all(
            {k.split("/", 1)[1] for k in fixed if k.startswith(prefix + "/")} == names
            for prefix in ("gradient", "parameter", "updated")
        ),
        "Inconsistent parameters",
    )
    for i, row in enumerate(data):
        require(set(row) == fixed, "Changed fields")
        for k, v in row.items():
            require(v.size and np.isfinite(v).all(), "Empty/nonfinite " + k)
            if not k.startswith(("batch/", "metric/")):
                require(v.dtype == np.dtype(cfg["dtype"]), "Unexpected dtype " + k + " got " + str(v.dtype))
            if k.startswith("batch/"):
                require(np.array_equal(v, data[0][k]), "Different batch at " + k)
        if cfg["case"] == "action_masking_rl_module":
            mask = row["batch/action_mask"]
            require(np.any(mask == 0) and np.array_equal(row["logits"] < -1e20, mask == 0), "Invalid masking")
        require(
            any(np.any(row[k]) for k in fixed if k.startswith("input_grad/obs")), "Zero observation gradient"
        )
        require(any(np.any(row["gradient/" + n]) for n in names), "Zero model gradient")
        require(
            any(not np.array_equal(row["updated/" + n], row["parameter/" + n]) for n in names), "No update"
        )
        if i:
            for name in names:
                previous = data[i - 1]["updated/" + name]
                if cfg["case"] == "custom_experiment" and i == 2 and cfg["dtype"] == "float64":
                    previous = previous.astype(np.float32).astype(np.float64)
                require(np.array_equal(row["parameter/" + name], previous), "Discontinuous " + name)


def per_policy(x, rows):
    from .policies import TARGETS

    keys = set(x["module"])
    require(keys == TARGETS[x["spec"]["case"]], "Policy count")
    require(set(x["rates"]) == keys, "Policy learning rates")
    for policy in sorted(keys):

        def split(row):
            return {
                "/".join([k.split("/")[0]] + k.split("/")[2:]): v
                for k, v in row.items()
                if k.split("/")[1] == policy
            }

        require(all(k.split("/")[1] in keys for k in rows[0]), "Unknown policy")
        names = [n.split("/", 1)[1] for n in x["parameters"] if n.startswith(policy + "/")]
        batch = [split(row) for row in rows]
        require("batch/loss_mask" in batch[0] and np.any(batch[0]["batch/loss_mask"]), "Training mask")
        if policy != "_intrinsic_curiosity_model":
            validate(dict(x, parameters=names, placement=split(x["placement"])), batch)
            continue
        require(
            set(split(x["placement"]).values()) == {"cpu" if x["spec"]["device"] == "cpu" else "cuda:0"},
            "ICM placement",
        )
        require(names and x["rates"][policy] == 0.0005, "ICM optimizer")
        for i, row in enumerate(batch):
            for k, v in row.items():
                require(v.size and np.isfinite(v).all(), "Invalid ICM field " + k)
                if k.startswith("batch/"):
                    require(np.array_equal(v, batch[0][k]), "ICM batch changed")
                    require(
                        np.array_equal(v, rows[i]["batch/default_policy/" + k[6:]]),
                        "ICM policy transitions differ",
                    )
            require(row["phi"].shape == row["next_phi"].shape and row["phi"].shape[-1] == 288, "ICM features")
            require(np.any(row["intrinsic"] > 0) and np.all(row["intrinsic"] >= 0), "Intrinsic rewards")
            require(
                np.allclose(np.mean(row["intrinsic"]), row["metric/forward_loss"], atol=ATOL, rtol=RTOL),
                "Forward loss",
            )
            require(
                np.allclose(
                    0.2 * row["metric/forward_loss"] + 0.8 * row["metric/inverse_loss"],
                    row["loss"],
                    atol=ATOL,
                    rtol=RTOL,
                ),
                "Curiosity objective",
            )
            require(
                all(np.any(row["input_grad/" + col]) for col in ["obs", "new_obs"]), "ICM input gradients"
            )
            for n in names:
                require(
                    row["gradient/" + n].shape == row["parameter/" + n].shape == row["updated/" + n].shape,
                    "ICM parameters",
                )
                if i:
                    require(
                        np.array_equal(row["parameter/" + n], batch[i - 1]["updated/" + n]), "ICM continuity"
                    )
            require(any(np.any(row["gradient/" + n]) for n in names), "ICM gradients")
            require(
                any(not np.array_equal(row["updated/" + n], row["parameter/" + n]) for n in names),
                "ICM update",
            )


def read(root, role):
    path = root / role
    x = json.loads((path / "run.json").read_bytes())
    cfg = x["spec"]
    row = profile(cfg["case"], cfg["device"], cfg["dtype"])
    require(
        cfg["source"] == row["source"]
        and cfg["digest"] == row["source_sha256"]
        and cfg["algo"] == row["profile"]
        and cfg["batch"] == row["batch"]
        and cfg["tf32"] == row.get("tf32")
        and cfg["reference_onednn"] == row.get("reference_onednn"),
        "Wrong source",
    )
    require(cfg["seed"] == 2026 and cfg["workers"] == 1 and cfg["version"] == lock()["version"], "Contract")
    if role != "jittor":
        require(x["torch_version"] == "2.11.0+cu128", "Reference version")
    require(cfg["atol"] == ATOL and cfg["rtol"] == RTOL and cfg["steps"] == 3, "Tolerance or steps")
    require(cfg["ray_commit"] == lock()["commit"] and cfg["source"] in lock()["examples"], "Source")
    require(cfg["tools"] == hashes(), "Measurement code changed")
    require(x["role"] == role and x["backend"] == role.split("-")[0], "Wrong backend")
    require(x["fallback"] == (0 if role == "jittor" else None), "Fallback")
    expected_core = row.get("core_commit", lock()["core_commit"])
    require(x["core"] == (expected_core if role == "jittor" else None), "Jittor revision")
    require(x["trace"] == sha(path / "trace.npz"), "Trace digest")
    files = ("weights.npz",) if cfg["algo"] in CHECKS else ("experience.json", "experience.npz")
    require(x["fixture"] == [sha(root / "torch" / n) for n in files], "Experience digest")
    if cfg["dtype"] == "float64":
        fp32 = json.loads((root.parent / "float32/torch/run.json").read_bytes())
        require(x["fixture"] == fp32["fixture"], "FP64 and FP32 used different native inputs")
        require(x.get("episodes_sha") == fp32.get("episodes_sha"), "FP64 episodes differ from FP32")
    if cfg["case"] in ("count_based_curiosity", "euclidian_distance_based_curiosity"):
        require(x["episodes_sha"] == sha(root / "torch/episodes.pkl"), "Episodes changed")
    with np.load(path / "trace.npz", allow_pickle=False) as f:
        require(all(k[:2] in {"0/", "1/", "2/"} for k in f.files), "Unexpected step")
        rows = [{k[2:]: f[k] for k in f.files if k.startswith(str(i) + "/")} for i in range(3)]
    from .policies import TARGETS

    if cfg["algo"] in CHECKS:
        want = "cuda:0" if cfg["device"] == "cuda" else "cpu"
        require(set(x["placement"].values()) == {want}, "Tensor placement")
        CHECKS[cfg["algo"]](x, rows)
    elif cfg["case"] in TARGETS:
        per_policy(x, rows)
        if cfg["case"] == "pretraining_single_agent_training_multi_agent":
            require(
                x["pretrain_digest"] == sha(root / "torch/pretrain.npz") and x["restored"] > 0, "Pretrain"
            )
            require(x["agent_map"] == {"0": "p0", "1": "p1"}, "Pretrain mapping")
        if cfg["case"] == "self_play_with_open_spiel":
            require(set(x["agent_map"].values()) == {"main", "random"}, "Opponent")
            require(set(x["module"]) == {"main"}, "Training scope")
    else:
        validate(x, rows)
        check_optim(x, rows)
    if cfg["algo"] == "vpg":
        require(x["learner"] == "VPGTorchLearner" and x["spec"]["algo"] == "vpg", "Wrong algorithm")
        require(len(x["rates"]) == 3, "Learning rate trajectory")
        if cfg["case"] == "custom_metrics_in_algorithm_training_step":
            require(len(x["timers"]) == 3, "Missing custom metrics")
        for row in rows:
            expected = -(row["logp"] * row["batch/returns_to_go"]).mean(dtype=np.float64)
            require(np.isclose(expected, row["loss"], atol=ATOL, rtol=RTOL), "Wrong VPG loss")

    if cfg["case"] == "migrate_modelv2_to_new_api_stack_by_config":
        require(x["legacy_parameters"] == len(x["parameters"]), "Legacy params")
        require(any(k.startswith("input_grad/state_in") for k in rows[0]), "State gradient")
    elif cfg["case"] in ("custom_experiment", "checkpoint_by_custom_criteria"):
        require(
            x["restored"] == [len(x["parameters"])] * (2 if cfg["case"] == "custom_experiment" else 1),
            "Model restoration",
        )
    return x, rows


def compare(left, right, repeat):
    a, rows = left
    b, refs = right
    for name in ("spec", "fixture", "module", "hardware"):
        require(a[name] == b[name], "Changed " + name)
    for name in ("python", "torch_file"):
        require((a[name] == b[name]) == repeat, "Interpreter isolation")
    for key in ("groups", "learner", "rates", "scheduled", "explicit_layers", "stages", "inactive"):
        require(a.get(key) == b.get(key), "Changed " + key)
    require(len(a.get("eval_logits", [])) == len(b.get("eval_logits", [])), "Evaluation count")
    if "eval_logits" in a:
        for v, r in zip(a["eval_logits"], b["eval_logits"]):
            require(
                v[:2] == r[:2] and np.allclose(v[2], r[2], atol=ATOL, rtol=RTOL), "Eval inference differs"
            )
    bad = []
    peak = [0.0] * 3
    for i, (row, ref) in enumerate(zip(rows, refs)):
        require(set(row) == set(ref), "Tensor keys")
        for k, v in row.items():
            r = ref[k]
            require(np.isfinite(v).all() and np.isfinite(r).all(), "Non-finite " + k)
            require(r.shape == v.shape and r.dtype == v.dtype, "Tensor shape/dtype " + k)
            if (k.startswith("parameter/") and not k.startswith("parameter/ppo/") and not i) or k.startswith(
                "batch/"
            ):
                require(np.array_equal(v, r), "Initial fixture " + k)
                continue
            diff = np.abs(v.astype(np.float64) - r)
            over = diff > ATOL + RTOL * np.abs(r.astype(np.float64))
            peak[i] = max(peak[i], float(diff.max()))
            lost = k.startswith(("gradient/", "input_grad/", "inner_grad/")) and np.any(r) and not np.any(v)
            if np.any(over) or lost:
                n = int(diff.argmax())
                bad.append(
                    dict(
                        step=i + 1,
                        name=k,
                        count=int(over.sum()),
                        max_abs=float(diff.max()),
                        index=n,
                        candidate=float(v.flat[n]),
                        reference=float(r.flat[n]),
                        lost=bool(lost),
                    )
                )
    return dict(
        first=not any(x["step"] == 1 and not x["name"].startswith("updated/") for x in bad),
        three=not bad,
        peak=peak,
        failures=bad,
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    ref = read(root, "torch")
    repeat = compare(read(root, "torch-repeat"), ref, True)
    other = compare(read(root, "jittor"), ref, False)
    result = dict(
        repeat=repeat,
        parity=other,
        source=ref[0]["spec"],
        module=ref[0]["module"],
        inputs={r: sha(root / r / "run.json") for r in ("torch", "torch-repeat", "jittor")},
    )
    (root / "comparison.json").write_text(json.dumps(result, indent=2))
    print(repeat["first"], repeat["three"], other["first"], other["three"], other["failures"][:1])
    sys.exit(int(not (repeat["three"] and other["three"])))
