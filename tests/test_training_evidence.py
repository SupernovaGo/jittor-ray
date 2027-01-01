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
    for (_, device), runs in records.items():
        assert device in ("cpu", "cuda")
        for row in runs.values():
            label, _, detail = training_evidence.details(row, en)
            assert label in support and detail in validation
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
