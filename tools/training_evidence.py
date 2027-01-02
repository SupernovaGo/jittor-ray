"""Validate compact, device-specific training comparisons and render their scope."""

import math
import re
from collections import defaultdict


# Filename, checkpoint coverage, Chinese/English descriptions of the measured slice.
TRAIN = {
    "fashion": ("torch_quick_start.py", "none", "FashionMNIST，每进程 64 张", "FashionMNIST, 64 images per worker"),
    "fashion_no_dropout": ("torch_fashion_mnist_example.py", "none", "FashionMNIST，每进程 16 张，关闭 Dropout",
                           "FashionMNIST, 16 images per worker, dropout off"),
    "mnist": ("mnist_pytorch.py", "none", "单次 Tune 试验，MNIST，批量 16", "One Tune trial, MNIST, batch 16"),
    "regression": ("tune_torch_regression_example.py", "replay", "奇偶分片，每进程 4 条，SGD",
                   "Even/odd split, 4 rows per worker, SGD"),
    "bert": ("transformers_torch_trainer_basic.py", "weights", "小型 BERT，五分类，关闭 Dropout",
             "Tiny BERT, five classes, dropout off"),
    "accelerate": ("accelerate_torch_trainer.py", "save_failed", "小型 BERT，二分类，关闭 Dropout",
                   "Tiny BERT, binary classification, dropout off"),
    "lightning": ("lightning_exp_tracking_tensorboard.py", "weights", "Lightning 2.2.5，固定样本与 TensorBoard 损失",
                  "Lightning 2.2.5, fixed samples and TensorBoard loss"),
    "trial": ("mnist_ptl_mini.py", "none", "Lightning 1.9.5，合成 MNIST，批量 32",
              "Lightning 1.9.5, synthetic MNIST, batch 32"),
    "linear": ("custom_trainer.py", "none", "三行数据，线性模型，保留 MSE 广播",
               "Three rows, linear model, original MSE broadcasting"),
}
CHECKPOINT = {
    "none": ("所选路径不含恢复", "No restore in this path"),
    "replay": ("从第 2 步恢复并重放第 3 步", "Step 3 replayed from step 2"),
    "weights": ("仅恢复模型权重", "Model weights restored only"),
    "fp32_restore": ("按 Ray 的 FP32 转换恢复权重", "Weights restored via Ray’s FP32 conversion"),
    "save_failed": ("保存整模型失败，未恢复", "Full-model save failed before restore"),
}


def require(condition, message):
    if not condition:
        raise ValueError("Training evidence: " + message)


def validate_learner(row, name):
    profile = row["profile"]
    require(profile in ("ppo", "ppo_iterations", "vpg", "maml", "ccppo", "bc_ppo", "appo", "cql") and row["workers"] == 1, "learner")
    restores = {"checkpoint_by_custom_criteria.py": 1, "custom_experiment.py": 2}.get(name)
    special = {"train_w_bc_finetune_w_ppo.py": "bc_ppo", "offline_rl.py": "cql",
               "appo_custom_algorithm_w_shared_data_actor.py": "appo"}
    if name in special or profile in special.values():
        require(special.get(name) == profile, "offline or APPO scope")
    if profile == "bc_ppo":
        restores = 1
        require(row.get("shared_parameters") == 8 and row["batch"] == 64 and
                row["learning_rates"] == [0.0008, 0.00002], "BC and PPO configuration")
        different = row.get("ppo_initial_differences")
        require(isinstance(different, int) and 0 <= different <= 12
                and (not different or not row["trajectory_passed"]), "PPO starting weights")
    if profile == "cql":
        require(row.get("unused_parameters") == 6 and row.get("optimizers") == 4
                and row["batch"] == 256, "CQL updates")
    if profile == "appo":
        require(row.get("reward_counts") == [63] * 3 and row["batch"] == 64, "reward delivery")
    transfer = name == "pretraining_single_agent_training_multi_agent.py"
    checkpoint = "weights" if restores or transfer else "none"
    if restores and row["dtype"] == "float64":
        checkpoint = "fp32_restore"
        errors = row.get("restore_max_abs", [])
        require(len(errors) == 3 and all(len(run) == restores and
                all(math.isfinite(v) and 0 <= v <= 1e-6 for v in run) for run in errors), "restore errors")
    else:
        require("restore_max_abs" not in row, "unexpected FP32 conversion")
    if transfer:
        require(row.get("transferred_parameters") == 6
                and re.fullmatch(r"[0-9a-f]{64}", row.get("pretrained_sha256", "")), "transfer")
    if name == "self_play_with_open_spiel.py":
        require(row.get("opponent") == "random", "OpenSpiel opponent")
    if name == "crashing_and_stalling_env.py":
        require(row.get("restarts") == 1 and row.get("injected_step") == 3, "environment restart")
    if name == "migrate_modelv2_to_new_api_stack_by_config.py":
        require(row.get("legacy_parameters") == 10, "ModelV2 parameters")
    require((profile == "ccppo") == (name == "centralized_critic.py"), "centralized critic")
    if profile == "ccppo":
        require(row.get("unused_parameters") == 6 and row["batch"] == 2
                and row.get("vf_clip") == 10 and row.get("clipped_steps") == [3], "critic coverage")
    require(row["batch"] > 0 and row["checkpoint"] == checkpoint, "learner scope")
    if restores:
        rates = 2 if profile == "bc_ppo" else 3
        require(row.get("restores") == restores and len(row["learning_rates"]) == rates, "restore coverage")
    if name == "fractional_gpus_per_learner.py":
        require(row["device"] == "cuda" and row.get("gpu_fraction") == 0.5, "GPU allocation")
    if name in ("custom_evaluation.py", "evaluation_parallel_to_training.py"):
        versions = [1, 2, 3] if name == "custom_evaluation.py" else [1, 2]
        require(row.get("eval_workers") == 2 and row["versions"] == versions
                and len(row["eval_steps"]) == 3 and min(row["eval_steps"]) > 0, "evaluation coverage")
    if name == "evaluation_parallel_to_training.py":
        counts = row.get("episode_counts", [])
        require(len(counts) == 3 and all(len(run) == 3 and all(isinstance(v, int) and v >= 4 for v in run)
                                        for run in counts), "parallel evaluation episodes")
    if name == "intrinsic_curiosity_model_based_curiosity.py":
        require(row.get("icm_profile") == {"forward_loss_weight": 0.2, "intrinsic_reward_coeff": 0.05,
                                           "features": 288}, "curiosity configuration")
    if name == "float16_training_and_inference.py":
        require(row["device"] == "cuda" and row["dtype"] == "float16" and row["scale"] == 1000
                and (row.get("atol"), row.get("rtol")) == (1e-3, 1e-2), "FP16 configuration")
        require(row.get("entropy_dtype") == ["float16", "float32"] and row["first_mismatch"]
                and row["first_mismatch"]["field"].startswith("scaled_grad/"), "missing FP16 mismatch")
    else:
        require(row["dtype"] != "float16" and "atol" not in row and "rtol" not in row, "precision")


def index(results, config, baseline):
    grouped = defaultdict(dict)
    if "training" not in results:
        return grouped
    data = results["training"]
    require(data["ray_commit"] == config["commit"] and data["core_commit"] == config["core_commit"],
            "revision differs from lock")
    require((data["torch"], data["seed"], data["steps"], data["atol"], data["rtol"])
            == ("2.11.0+cu128", 2026, 3, 1e-6, 1e-5), "unexpected comparison settings")
    seen = set()
    for row in data["records"]:
        task, device, dtype = row["task"], row["device"], row["dtype"]
        src = baseline.get(task, {}).get((device, "jittor"))
        require(src and row["source"] == src["source"] and row["source_sha256"] == src["source_sha256"],
                "source or device does not match the official selection")
        require(device in ("cpu", "cuda") and dtype in ("float16", "float32", "float64"), "device or dtype")
        require((device == "cuda") == ("RTX 4090" in row["hardware"]) and row["hardware"], "hardware")
        require(row["fallback"] == 0 and row["workers"] >= 1, "fallback or worker count")
        profile = row["profile"]
        rl = row["source"].startswith("rllib/")
        name = row["source"].split("/")[-1]
        if profile == "trial" or name == "migrate_modelv2_to_new_api_stack_by_config.py":
            require(any(
                rev["core_commit"] == row.get("core_commit")
                and run["task_id"] == task and run["device"] == device
                and (run["mode"] == "migration" if profile != "trial" else
                     (run.get("trial_config") == row["trial_config"]
                      and run.get("launcher_sha256") == row["launcher_sha256"]))
                and all(run["outcomes"][k]["status"] == "passed" for k in ("torch", "jittor"))
                for rev in results["l1_retests"] for run in rev["runs"]
            ), "trial differs from the paired L1 configuration")
        else:
            require("core_commit" not in row, "unexpected revision override")
        if rl:
            validate_learner(row, name)
        else:
            require(profile in TRAIN and row["source"].endswith("/" + TRAIN[profile][0])
                    and row["checkpoint"] == TRAIN[profile][1] and (profile == "trial" or dtype == "float32"),
                    "training scope")
        hashes = [row["measurement_sha256"], *row["inputs"].values(), *row["reports"]]
        if rl:
            hashes.append(row["fixture_sha256"])
        if profile == "trial" or "comparator_sha256" in row:
            hashes.append(row["comparator_sha256"])
        if row["checkpoint"] == "replay":
            hashes.append(row["resume_sha256"])
        require(set(row["inputs"]) == {"torch", "torch-repeat", "jittor"} and
                len(row["reports"]) == (1 if rl or profile in ("trial", "fashion", "fashion_no_dropout") else 2), "incomplete comparison")
        require(all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes), "artifact digest")
        artifacts = [*row["inputs"].values(), *row["reports"]]
        require(len(set(artifacts)) == len(artifacts) and not seen.intersection(artifacts),
                "reused run or comparison report")
        seen.update(artifacts)
        peaks = row["max_abs"]
        require(len(peaks) == 3 and all(math.isfinite(p) and p >= 0 for p in peaks)
                and row["repeat_max_abs"] == [0, 0, 0], "trajectory or native repeat")
        # The comparator applies atol + rtol * abs(reference) per element.
        # A single absolute peak cannot establish whether that test passed.
        error = row["first_mismatch"]
        if error is not None:
            require(1 <= error["step"] <= 3 and 0 <= error["max_abs"] <= peaks[error["step"] - 1]
                    and re.fullmatch(r"[\w./-]+", error["field"]), "invalid mismatch")
        require(row["trajectory_passed"] is (error is None), "inconsistent comparison")
        by_dtype = grouped[task, device]
        key = dtype
        if name == "migrate_modelv2_to_new_api_stack_by_config.py" and "reference_onednn" in row:
            require(dtype == "float32" and row["reference_onednn"] is False, "native CPU reference")
            key = "float32_without_onednn"
        if "rollout" in row:
            require(profile == "ppo" and row["rollout"] in ("resampled", "seeded"), "sampling mode")
            key += "_" + row["rollout"]
        require(key not in by_dtype, "duplicate device/dtype")
        by_dtype[key] = row
    for records in grouped.values():
        require(len({(r["profile"], r["hardware"], r["workers"], r.get("core_commit"), r.get("batch"))
                     for r in records.values()}) == 1, "mismatched precision comparison scope")
        for key, comparison in records.items():
            if key.startswith("float64") and comparison["source"].startswith("rllib/"):
                base = key.replace("float64", "float32")
                require(base in records and records[base]["fixture_sha256"] == comparison["fixture_sha256"],
                        "FP64 replay uses different inputs")
        if "float32_without_onednn" in records:
            require("float32" in records and records["float32"]["fixture_sha256"] ==
                    records["float32_without_onednn"]["fixture_sha256"], "migration replay")
        require(set(records) == {"float16"} or "float32" in records, "missing original FP32 comparison")
        if "float32_seeded" in records:
            for precision in ("float32", "float64"):
                if precision in records:
                    records[precision] = dict(records[precision], rollout="original")
    return grouped


def details(row, en):
    profile = row["profile"]
    if profile in TRAIN:
        scope = TRAIN[profile][2 + en]
    elif profile == "bc_ppo":
        scope = ("行为克隆和 PPO 各三步，批量 64", "Three steps each of BC and PPO, batch size 64")[en]
    elif profile == "cql":
        scope = ("CQL，256 条固定转移，双 Q 网络与目标更新", "CQL, 256 fixed transitions, twin Q and target updates")[en]
    elif profile == "appo":
        scope = ("APPO，共享 Actor 每步传递 63 个奖励", "APPO, 63 rewards per update via a shared actor")[en]
    elif profile == "ccppo":
        scope = ("集中式价值函数，2 条样本，第 3 步价值损失截断",
                 "Centralized critic, two samples, clipped value loss at step 3")[en]
    elif profile == "maml":
        scope = ("MAML，内外层各 5 个样本", "MAML, five inner and five outer samples")[en]
    else:
        algo = "VPG" if profile == "vpg" else "PPO"
        unit = ("回合", "episodes") if algo == "VPG" else ("环境步", "env steps")
        scope = f"{algo} · {row['batch']} {unit[en]}"
        if profile == "ppo_iterations":
            scope += ("，三轮迭代", ", three iterations")[en]
    if row["source"].endswith("/custom_logger.py"):
        scope += ("，固定回报和策略损失日志", ", fixed return and policy loss logging")[en]
    if row["source"].endswith("/custom_progress_reporter.py"):
        scope += ("，三策略映射和报告列", ", three policy mappings and reporter columns")[en]
    if "eval_workers" in row:
        scope += ("，2 个评估进程", ", two evaluation workers")[en]
    if "episode_counts" in row:
        counts = [v for run in row["episode_counts"] for v in run]
        extent = str(min(counts)) if min(counts) == max(counts) else f"{min(counts)}–{max(counts)}"
        scope += (f"，每轮评估 {extent} 回合", f", {extent} evaluation episodes per iteration")[en]
    if "transferred_parameters" in row:
        scope += ("，单策略权重迁移到双策略训练", ", single-policy weights transferred to two-policy training")[en]
    if "opponent" in row:
        scope += ("，OpenSpiel 随机对手，仅更新主策略", ", OpenSpiel random opponent, main policy updates only")[en]
    if "restarts" in row:
        scope += ("，第 3 个环境步注入故障并重启一次", ", one environment restart after a fault at step 3")[en]
    if "gpu_fraction" in row:
        scope += ("，Ray 分配 0.5 GPU", ", 0.5 GPU assigned by Ray")[en]
    if "icm_profile" in row:
        scope += ("，策略与好奇心模块", ", policy and curiosity modules")[en]
    if "restores" in row:
        scope += ("，恢复次数 ", ", restores ")[en] + str(row["restores"])
    if "legacy_parameters" in row:
        scope += ("，ModelV2 循环状态", ", ModelV2 recurrent state")[en]
    if "scale" in row:
        scope += " · scale 1000 · atol 1e-3 · rtol 1e-2"
    workers = row["workers"]
    count = f"{workers} worker" + ("s" if workers != 1 else "") if en else f"{workers} 个进程"
    scope += f" · {count} · {row['hardware']}"
    dtype = {"float16": "FP16", "float32": "FP32", "float64": "FP64"}[row["dtype"]]
    if row.get("rollout") == "original":
        dtype += ("（原始批次）", " (original batch)")[en]
    elif row.get("rollout") == "seeded":
        dtype += ("（固定环境种子）", " (seeded reset)")[en]
    elif row.get("rollout") == "resampled":
        dtype += ("（重新采样）", " (fresh rollout)")[en]
    if "legacy_parameters" in row:
        if row.get("reference_onednn") is False:
            dtype += ("（原生关闭 oneDNN）", " (native oneDNN off)")[en]
        else:
            dtype += ("（原生默认）", " (native default)")[en]
    error = row["first_mismatch"]
    if row.get("ppo_initial_differences"):
        label = ("L2 未通过，PPO 初始权重不同，L3 超差",
                 "L2 incomplete, PPO initial weights differ, L3 mismatch")[en]
    elif row["checkpoint"] == "save_failed":
        label = ("L2/L3 阻塞", "L2/L3 blocked")[en]
    elif error:
        l2 = error["step"] > 1 or error["field"].startswith("updated/")
        label = ("L2 通过，L3 超差", "L2 passed, L3 mismatch")[en] if l2 else ("L2/L3 超差", "L2/L3 mismatch")[en]
    else:
        label = ("L2/L3 通过", "L2/L3 passed")[en]
    peaks = " / ".join(f"{v:.3g}" for v in row["max_abs"])
    evidence = f"{dtype} · {peaks} · {CHECKPOINT[row['checkpoint']][en]} · `{row['reports'][0][:12]}`"
    if row["profile"] in ("fashion", "fashion_no_dropout"):
        page = "quickstart.en.md" if en else "quickstart.md"
        label_link = "Run comparison" if en else "复现对照"
        evidence += f" · [{label_link}]({page}#fashion)"
    elif profile != "accelerate" and row["dtype"] != "float16":
        page = "training.en.md" if en else "training.md"
        label_link = "Run current configuration" if en else "运行当前配置"
        case = row["source"].rsplit("/", 1)[-1].removesuffix(".py")
        evidence += f" · [{label_link}]({page}) · `{case}`"
    if error:
        evidence += (" · 第 {step} 步", " · step {step}")[en].format(**error) + f" `{error['field']}`"
    if "ppo_initial_differences" in row:
        n = row["ppo_initial_differences"]
        evidence += (f" · PPO 初始参数中有 {n}/12 个张量不同", f" · {n}/12 PPO starting tensors differ")[en]
    if "restore_max_abs" in row:
        peak = max(max(run) for run in row["restore_max_abs"])
        evidence += (" · 恢复最大绝对差 ", " · max absolute restore error ")[en] + f"{peak:.3g}"
    if "entropy_dtype" in row:
        evidence += (" · 熵指标类型不同", " · entropy dtype mismatch")[en]
    return f"{dtype} {label}", scope, evidence
