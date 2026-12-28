"""Render paired example retests without replacing the original L1 totals."""
import re

from l1_baseline import BACKENDS, DEVICES, LABELS, passed

SCOPES = {
    "representative": ("代表配置", "Representative"),
    "explicit_activation": ("显式激活层", "Explicit activation"),
    "tiny_bert": ("小型 BERT", "Tiny BERT"),
    "tiny_gpt2": ("小型 GPT-2", "Tiny GPT-2"),
    "tiny_distilbert": ("小型 DistilBERT", "Tiny DistilBERT"),
    "offline_detection": ("离线检测", "Offline detection"),
    "vision_source": ("真实 torchvision", "Pinned torchvision"),
    "ax_search": ("Ax 搜索", "Ax search"),
    "tensorboard_cpu": ("双进程训练", "Two-worker training"),
    "migration": ("策略迁移", "Policy migration"),
    "synthetic_mnist": ("合成数据", "Synthetic data"),
}


SOURCE_FILES = {
    "ax_search": {"ax_example.py"},
    "tensorboard_cpu": {"lightning_exp_tracking_tensorboard.py"},
    "migration": {"migrate_modelv2_to_new_api_stack_by_config.py"},
    "synthetic_mnist": {"mnist_ptl_mini.py"},
    "tiny_bert": {"transformers_torch_trainer_basic.py"},
    "tiny_gpt2": {"streaming_tutorial.py"},
    "tiny_distilbert": {"distilbert.py"},
    "offline_detection": {"batch_inference_object_detection.ipynb"},
    "vision_source": {"torch_quick_start.py", "torch_fashion_mnist_example.py"},
}


def index(meta, config, baseline):
    revision = meta["core_commit"]
    if meta["ray_commit"] != config["commit"] or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Invalid L1 retest revision")
    by_device = {}
    for run in meta["runs"]:
        task, device, mode = run["task_id"], run["device"], run["mode"]
        original = baseline.get(task, {}).get((device, "jittor"))
        if device not in DEVICES or not original or mode not in SCOPES:
            raise ValueError("Unknown L1 retest selection")
        if run["source_sha256"] != original["source_sha256"]:
            raise ValueError("Wrong L1 retest source")
        if mode == "explicit_activation" and not original["source"].startswith("rllib/"):
            raise ValueError("Expected an RLlib source")
        if mode in SOURCE_FILES and original["source"].rsplit("/", 1)[-1] not in SOURCE_FILES[mode]:
            raise ValueError("Incompatible retest scope and source")
        if not run["job"].isdigit() or set(run["outcomes"]) != set(BACKENDS):
            raise ValueError("Missing paired L1 results")
        for record in run["outcomes"].values():
            if record["status"] not in ("passed", "failed", "incomplete"):
                raise ValueError("Invalid L1 retest status")
            if not re.fullmatch("[0-9a-f]{64}", record["artifact_sha256"]):
                raise ValueError("Invalid L1 retest artifact")
        modes = by_device.setdefault((task, device), {})
        if mode in modes:
            raise ValueError("Duplicate L1 retest")
        modes[mode] = run
    return by_device


def passed_tasks(retests, baseline):
    """Count a task once, requiring the same paired scope on all selected devices."""
    selected = {task for task, _ in retests}
    completed = set()
    for task in selected:
        modes = []
        for device in DEVICES:
            if (device, "jittor") not in baseline[task]:
                continue
            runs = retests.get((task, device), {})
            modes.append({name for name, run in runs.items()
                          if all(r["status"] == "passed" for r in run["outcomes"].values())})
        if modes and set.intersection(*modes):
            completed.add(task)
    return completed


def counts(retests, baseline):
    return len(passed_tasks(retests, baseline)), len({task for task, _ in retests})


def coverage(revisions, baseline):
    """A revision must pass on its own. Never join devices across revisions."""
    original = {task for task, cells in baseline.items() if passed(cells, "jittor")}
    completed = set(original)
    for batch in revisions.values():
        completed.update(passed_tasks(batch, baseline))
    return completed, completed - original


def coverage_summary(revisions, baseline, en):
    completed, added = coverage(revisions, baseline)
    external = {task for task, cells in baseline.items()
                if any(row["external"] for row in cells.values())}
    total = len(baseline)
    internal = f"{len(completed - external)}/{total - len(external)}"
    if en:
        return (f"**Jittor L1 · {len(completed)}/{total} tasks passed across revisions** "
                f"({len(added)} additional tasks from retests). Excluding external framework "
                f"checks, the count is {internal}. Each retest requires both backends to pass "
                "the same configuration on all selected devices at one revision. "
                "This includes offline inference and explicit model settings.")
    return (f"**Jittor L1 跨版本累计通过 {len(completed)}/{total} 项**，"
            f"其中复测新增 {len(added)} 项。扣除外部框架环境检查后为 {internal}。"
            "复测要求在同一版本、同一配置下，两个框架均通过全部所选设备。"
            "包含离线推理和显式模型配置。")


def progress_section(revisions, baseline, tasks, en):
    """Link each newly covered task to the runs that establish its status."""
    if not revisions:
        return ""
    _, added = coverage(revisions, baseline)
    lines = [coverage_summary(revisions, baseline, en)]
    if added:
        lines.extend(["", "| Additional passes | Jittor revisions |" if en else
                      "| 复测新增通过任务 | Jittor 版本 |", "|---|---|"])
        page = "validation.en.md" if en else "validation.md"
        by_revision = {ref: passed_tasks(batch, baseline) for ref, batch in revisions.items()}
        for task in tasks:
            key = task["id"]
            if key in added:
                title = task["en" if en else "zh"]
                refs = ", ".join(f"`{ref[:8]}`" for ref, ids in by_revision.items() if key in ids)
                lines.append(f"| [{title}]({page}#{key}) | {refs} |")
    return "\n".join(lines)


def index_revisions(results, config, table):
    revisions = {}
    for batch in results.get("l1_retests", []):
        revision = batch["core_commit"]
        if revision in revisions:
            raise ValueError("Duplicate L1 retest revision")
        revisions[revision] = index(batch, config, table)
    return revisions


def summary(retests, baseline, revision, en):
    passed, total = counts(retests, baseline)
    if en:
        note = " Includes explicit settings and offline inference." if any(
            "offline_detection" in modes for modes in retests.values()) else ""
        return (f"Retest on `{revision[:8]}` · {passed}/{total} tasks passed with both backends "
                f"using the same configuration on all selected devices.{note} "
                "The historical L1 totals are unchanged.")
    note = "含显式配置和离线推理。" if any(
        "offline_detection" in modes for modes in retests.values()) else ""
    return (f"`{revision[:8]}` 复测 · {passed}/{total} 项在同一配置下，两端均通过全部所选设备。"
            f"{note}单独统计，不改变 L1 基线总数。")


def details(run, revision, en):
    scope = SCOPES[run["mode"]][en]
    outcomes = run["outcomes"]
    torch = LABELS[outcomes["torch"]["status"]][en]
    jt = LABELS[outcomes["jittor"]["status"]][en]
    if run["mode"] == "ax_search":
        note = "Ax search, 10 trials" if en else "Ax 搜索，10 次试验"
    elif run["mode"] == "tensorboard_cpu":
        note = ("Lightning TensorBoard, two CPU workers, 5 epochs" if en else
                "Lightning TensorBoard，两个 CPU 训练进程，5 轮")
    elif run["mode"] == "migration":
        note = "Policy migration, return threshold 350" if en else "策略迁移，回报阈值 350"
    elif run["mode"] == "synthetic_mnist":
        note = ("Lightning Tune, synthetic grayscale images (128 train, 64 test), 1 trial, 1 epoch"
                if en else "Lightning Tune，合成灰度图（训练 128 张、测试 64 张），1 次试验，1 轮")
    elif run["mode"] in ("tiny_gpt2", "tiny_distilbert"):
        response = (("流式响应分块", "streamed response chunks") if run["mode"] == "tiny_gpt2"
                    else ("分类标签和分数范围", "class label and score range"))
        note = (f"{scope}, offline random weights, HTTP 200 and {response[1]}, no quality check"
                if en else f"{scope}，离线随机权重，验证 HTTP 200 和{response[0]}，不评估模型质量")
    elif run["mode"] == "explicit_activation":
        note = "Explicit ReLU in Torch model settings" if en else "在 Torch 模型配置中显式选用 ReLU"
    elif run["mode"] == "tiny_bert":
        note = ("Tiny BERT, synthetic text, two workers, three steps and a checkpoint" if en else
                "小型 BERT、合成文本、两个训练进程、3 步及检查点")
    elif run["mode"] == "vision_source":
        note = "torchvision `42603011` · " + ("local FashionMNIST" if en else "本地 FashionMNIST")
    elif run["mode"] == "offline_detection":
        note = ("4 synthetic images, random weights, resize 64, Jittor vision ops" if en else
                "4 张合成图、随机权重、缩放至 64、显式绑定 Jittor 视觉算子")
    else:
        note = scope
    return (f"{revision[:8]} {scope} {jt}", f"`{revision[:8]}` · {note}",
            f"Jittor {jt} · PyTorch {torch} · Slurm `{run['job']}`")
