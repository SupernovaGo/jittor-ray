"""Keep device, dtype, checkpoint and numeric evidence separate from L1."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import l1_baseline
import training_evidence
from runtime import verify_sources
from support_matrix import render, tasks


@pytest.fixture
def evidence():
    config = verify_sources()
    results = json.loads((ROOT / "support/results.json").read_bytes())
    table = l1_baseline.load(results["l1_baseline"], config, tasks(config)[1:])
    return results, config, table


@pytest.mark.parametrize("en", [False, True])
def test_selected_training_evidence(evidence, en):
    results, config, table = evidence
    records = training_evidence.index(results, config, table)
    support, validation = render(config, results, en)
    assert "training-comparisons" in validation
    for (task, device), runs in records.items():
        section = validation.split(f'<a id="{task}"></a>', 1)[1].split('<a id=', 1)[0]
        device_row = next(line for line in section.splitlines() if line.startswith(f"| {device.upper()} |"))
        task_row = next(line for line in support.splitlines() if f"#{task})" in line)
        for row in runs.values():
            label, _, detail = training_evidence.details(row, en)
            assert label in task_row and label in device_row and detail in device_row
            if row["checkpoint"] == "save_failed":
                assert ("blocked" if en else "阻塞") in label
            if row["first_mismatch"]:
                assert ("L3 mismatch" if en else "L3 超差") in label
                if "float64" in runs:
                    assert "FP64" in training_evidence.details(runs["float64"], en)[0]


@pytest.mark.parametrize("field,value", [
    ("source_sha256", "a" * 64), ("fallback", 1), ("device", "ascend"),
    ("inputs", {}), ("reports", []), ("max_abs", [0, 0, float("nan")]),
    ("repeat_max_abs", [1, 0, 0]), ("trajectory_passed", False),
])
def test_reject_changed_comparison(evidence, field, value):
    results, config, table = evidence
    results["training"]["records"][0][field] = value
    with pytest.raises(ValueError):
        training_evidence.index(results, config, table)


@pytest.mark.parametrize("reuse", ["reference", "other_device", "comparison"])
def test_independent_run_and_report_digests(evidence, reuse):
    results, config, table = evidence
    first, second = results["training"]["records"][:2]
    if reuse == "reference":
        first["inputs"]["torch-repeat"] = first["inputs"]["torch"]
    elif reuse == "other_device":
        second["inputs"]["jittor"] = first["inputs"]["jittor"]
    else:
        row = next(r for r in results["training"]["records"] if len(r["reports"]) == 2)
        row["reports"][1] = row["reports"][0]
    with pytest.raises(ValueError, match="reused"):
        training_evidence.index(results, config, table)


def test_no_inferred_checkpoint_success(evidence):
    results, config, table = evidence
    failed = next(r for r in results["training"]["records"] if r["checkpoint"] == "save_failed")
    failed["checkpoint"] = "weights"
    with pytest.raises(ValueError):
        training_evidence.index(results, config, table)


def test_no_erasing_original_dtype(evidence):
    results, config, table = evidence
    records = results["training"]["records"]
    records.remove(next(r for r in records if r["first_mismatch"]))
    with pytest.raises(ValueError):
        training_evidence.index(results, config, table)


def test_trial_must_match_an_independent_l1_pair(evidence):
    results, config, table = evidence
    trial = next(r for r in results["training"]["records"] if r["profile"] == "trial")
    trial["core_commit"] = config["core_commit"]
    with pytest.raises(ValueError, match="paired L1"):
        training_evidence.index(results, config, table)


@pytest.mark.parametrize("field,value", [
    ("atol", 0.1), ("scale", 1), ("first_mismatch", None), ("dtype", "float32"),
])
def test_preserve_half_precision_outcome(evidence, field, value):
    results, config, table = evidence
    record = next(r for r in results["training"]["records"] if r["dtype"] == "float16")
    record[field] = value
    with pytest.raises(ValueError):
        training_evidence.index(results, config, table)


@pytest.mark.parametrize("field,value", [
    ("restores", 0), ("gpu_fraction", 1.0), ("eval_workers", 0), ("icm_profile", {}),
    ("restore_max_abs", [[0.2]] * 3), ("episode_counts", [[4, 0, 4]] * 3),
    ("pretrained_sha256", "invalid"), ("transferred_parameters", 0), ("opponent", "main"),
    ("restarts", 0), ("injected_step", 2), ("unused_parameters", 0), ("clipped_steps", []),
    ("legacy_parameters", 0), ("shared_parameters", 0), ("ppo_initial_differences", -1),
    ("optimizers", 3), ("reward_counts", [0, 0, 0]),
])
def test_missing_task_specific_evidence(evidence, field, value):
    results, config, table = evidence
    record = next(r for r in results["training"]["records"] if field in r)
    record[field] = value
    with pytest.raises(ValueError):
        training_evidence.index(results, config, table)


def test_native_kernel_replay_requires_identical_fixture(evidence):
    results, config, table = evidence
    record = next(r for r in results["training"]["records"]
                  if "legacy_parameters" in r and r.get("reference_onednn") is False)
    record["fixture_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="migration replay"):
        training_evidence.index(results, config, table)


@pytest.mark.parametrize("en", [False, True])
def test_cloning_mismatch_propagates_to_ppo(evidence, en):
    results, config, table = evidence
    records = training_evidence.index(results, config, table)
    pair = next(item for item in records.values() if item.get("float32", {}).get("profile") == "bc_ppo")
    assert pair["float32"]["ppo_initial_differences"] > 0
    label = training_evidence.details(pair["float32"], en)[0]
    assert ("L2 incomplete" if en else "L2 未通过") in label
    assert pair["float64"]["ppo_initial_differences"] == 0
    assert pair["float64"]["checkpoint"] == "fp32_restore"


def test_learner_precision_replay_requires_identical_inputs(evidence):
    results, config, table = evidence
    record = next(r for r in results["training"]["records"]
                  if r["profile"] == "ppo" and r["dtype"] == "float64")
    record["fixture_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="FP64 replay"):
        training_evidence.index(results, config, table)
