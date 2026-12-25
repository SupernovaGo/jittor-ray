"""Render paired example retests without replacing the original L1 totals."""
import re

from l1_baseline import BACKENDS, DEVICES, LABELS

SCOPES = {
    "representative": ("代表配置", "Representative"),
    "explicit_activation": ("显式激活层", "Explicit activation"),
    "tiny_bert": ("小型 BERT", "Tiny BERT"),
    "tiny_gpt2": ("小型 GPT-2", "Tiny GPT-2"),
    "tiny_distilbert": ("小型 DistilBERT", "Tiny DistilBERT"),
    "offline_detection": ("离线检测", "Offline detection"),
    "vision_source": ("真实 torchvision", "Pinned torchvision"),
}


SOURCE_FILES = {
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


def counts(retests, baseline):
    """Count a task once, requiring the same paired scope on all selected devices."""
    selected = {task for task, _ in retests}
    passed = 0
    for task in selected:
        modes = []
        for device in DEVICES:
            if (device, "jittor") not in baseline[task]:
                continue
            runs = retests.get((task, device), {})
            modes.append({name for name, run in runs.items()
                          if all(r["status"] == "passed" for r in run["outcomes"].values())})
        if modes and set.intersection(*modes):
            passed += 1
    return passed, len(selected)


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
    if run["mode"] == "explicit_activation":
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
