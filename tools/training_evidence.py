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
    "save_failed": ("保存整模型失败，未恢复", "Full-model save failed before restore"),
}


def require(condition, message):
    if not condition:
        raise ValueError("Training evidence: " + message)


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
        require(device in ("cpu", "cuda") and dtype in ("float32", "float64"), "device or dtype")
        require((device == "cuda") == ("RTX 4090" in row["hardware"]) and row["hardware"], "hardware")
        require(row["fallback"] == 0 and row["workers"] >= 1, "fallback or worker count")
        profile = row["profile"]
        rl = row["source"].startswith("rllib/")
        if profile == "trial":
            require(any(
                rev["core_commit"] == row.get("core_commit")
                and run["task_id"] == task and run["device"] == device
                and run.get("trial_config") == row["trial_config"]
                and run.get("launcher_sha256") == row["launcher_sha256"]
                and all(run["outcomes"][k]["status"] == "passed" for k in ("torch", "jittor"))
                for rev in results["l1_retests"] for run in rev["runs"]
            ), "trial differs from the paired L1 configuration")
        else:
            require("core_commit" not in row, "unexpected revision override")
        if rl:
            require(profile in ("ppo", "ppo_iterations", "vpg") and row["workers"] == 1, "learner")
            require(row["batch"] > 0 and row["checkpoint"] == "none", "learner scope")
        else:
            require(profile in TRAIN and row["source"].endswith("/" + TRAIN[profile][0])
                    and row["checkpoint"] == TRAIN[profile][1] and (profile == "trial" or dtype == "float32"),
                    "training scope")
        hashes = [row["measurement_sha256"], *row["inputs"].values(), *row["reports"]]
        if rl:
            hashes.append(row["fixture_sha256"])
        if profile == "trial":
            hashes.append(row["comparator_sha256"])
        if row["checkpoint"] == "replay":
            hashes.append(row["resume_sha256"])
        require(set(row["inputs"]) == {"torch", "torch-repeat", "jittor"} and
                len(row["reports"]) == (1 if rl or profile == "trial" else 2), "incomplete comparison")
        require(all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes), "artifact digest")
        require(not seen.intersection(row["reports"]), "reused report")
        seen.update(row["reports"])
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
        require(dtype not in by_dtype, "duplicate device/dtype")
        by_dtype[dtype] = row
    for records in grouped.values():
        require(len({(r["profile"], r["hardware"], r["workers"], r.get("core_commit"), r.get("batch"))
                     for r in records.values()}) == 1, "mismatched precision comparison scope")
        require("float32" in records, "missing original FP32 comparison")
    return grouped


def details(row, en):
    profile = row["profile"]
    if profile in TRAIN:
        scope = TRAIN[profile][2 + en]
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
    workers = row["workers"]
    count = f"{workers} worker" + ("s" if workers != 1 else "") if en else f"{workers} 个进程"
    scope += f" · {count} · {row['hardware']}"
    dtype = {"float32": "FP32", "float64": "FP64"}[row["dtype"]]
    error = row["first_mismatch"]
    if row["checkpoint"] == "save_failed":
        label = ("L2/L3 阻塞", "L2/L3 blocked")[en]
    elif error:
        l2 = error["step"] > 1 or error["field"].startswith("updated/")
        label = ("L2 通过，L3 超差", "L2 passed, L3 mismatch")[en] if l2 else ("L2/L3 超差", "L2/L3 mismatch")[en]
    else:
        label = ("L2/L3 通过", "L2/L3 passed")[en]
    peaks = " / ".join(f"{v:.3g}" for v in row["max_abs"])
    evidence = f"{dtype} · {peaks} · {CHECKPOINT[row['checkpoint']][en]} · `{row['reports'][0][:12]}`"
    if error:
        evidence += (" · 第 {step} 步", " · step {step}")[en].format(**error) + f" `{error['field']}`"
    return f"{dtype} {label}", scope, evidence
