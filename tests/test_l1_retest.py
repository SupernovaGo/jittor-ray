"""Check that per-configuration evidence stays separate from pinned support."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import l1_baseline
import l1_retest
from runtime import verify_sources
from support_matrix import render, tasks


@pytest.fixture
def evidence():
    config = verify_sources()
    results = json.loads((ROOT / "support/results.json").read_bytes())
    table = l1_baseline.load(results["l1_baseline"], config, tasks(config)[1:])
    return config, results, table


@pytest.mark.parametrize("en", [False, True])
def test_retests_link_the_selected_devices_only(evidence, en):
    config, results, table = evidence
    support, ledger = render(config, results, en)
    for batch in results["l1_retests"]:
        assert batch["core_commit"][:8] in support
        expected = l1_retest.index(batch, config, table)
        rows = [row for row in support.splitlines() if row.startswith("| [")][1:]
        for task, row in zip(tasks(config)[1:], rows, strict=True):
            section = ledger.split(f'<a id="{task["id"]}"></a>')[1].split("<a id=")[0]
            for device, cell in zip(("cpu", "cuda", "rocm", "ascend"), row.split("|")[2:6]):
                records = expected.get((task["id"], device), {})
                assert cell.count(batch["core_commit"][:8]) == len(records)
                for record in records.values():
                    label, _, evidence_text = l1_retest.details(record, batch["core_commit"], en)
                    assert label in cell and evidence_text in section
    assert l1_baseline.summary(table, en) in support


@pytest.mark.parametrize("error", [
    "duplicate", "missing_oracle", "bad_device", "missing_hash", "bad_source",
    "stale_ray", "bad_mode", "bad_status", "missing_job", "wrong_scope",
])
def test_reject_invalid_retests(evidence, error):
    config, results, table = evidence
    batch = results["l1_retests"][-1]
    run = batch["runs"][0]
    if error == "duplicate":
        batch["runs"].append(run)
    elif error == "missing_oracle":
        del run["outcomes"]["torch"]
    elif error == "bad_device":
        run["device"] = "rocm"
    elif error == "missing_hash":
        run["outcomes"]["jittor"]["artifact_sha256"] = ""
    elif error == "bad_source":
        run["source_sha256"] = "0" * 64
    elif error == "stale_ray":
        batch["ray_commit"] = "0" * 40
    elif error == "bad_mode":
        run["mode"] = "other"
    elif error == "bad_status":
        run["outcomes"]["jittor"]["status"] = "ok"
    elif error == "wrong_scope":
        run["mode"] = "tiny_gpt2" if run["mode"] != "tiny_gpt2" else "offline_detection"
    elif error == "missing_job":
        run["job"] = ""
    with pytest.raises(ValueError):
        l1_retest.index(batch, config, table)


def test_count_requires_both_backends_and_the_same_mode_on_each_device():
    task = "trial"
    table = {task: {("cpu", "jittor"): {}, ("cuda", "jittor"): {}}}
    ok = {"outcomes": {"torch": {"status": "passed"}, "jittor": {"status": "passed"}}}
    pairs = {(task, "cpu"): {"representative": ok}}
    assert l1_retest.counts(pairs, table) == (0, 1)
    pairs[task, "cuda"] = {"explicit_activation": ok}
    assert l1_retest.counts(pairs, table) == (0, 1)
    pairs[task, "cpu"]["explicit_activation"] = ok
    assert l1_retest.counts(pairs, table) == (1, 1)
    ok["outcomes"]["torch"]["status"] = "failed"
    assert l1_retest.counts(pairs, table) == (0, 1)


def test_reject_duplicate_revision(evidence):
    config, results, _ = evidence
    results["l1_retests"].append(results["l1_retests"][0])
    with pytest.raises(ValueError, match="Duplicate L1 retest revision"):
        render(config, results, False)


@pytest.mark.parametrize("en", [False, True])
def test_retest_scope_describes_actual_inputs(evidence, en):
    config, results, table = evidence
    _, ledger = render(config, results, en)
    expected = {
        "mnist_ptl_mini.py": ("合成灰度图", "synthetic grayscale images"),
        "lightning_exp_tracking_tensorboard.py": ("两个 CPU 训练进程", "two CPU workers"),
        "streaming_tutorial.py": ("流式响应分块", "streamed response chunks"),
        "distilbert.py": ("分类标签和分数范围", "class label and score range"),
        "ax_example.py": ("10 次试验", "10 trials"),
        "migrate_modelv2_to_new_api_stack_by_config.py": ("回报阈值 350", "return threshold 350"),
    }
    found = set()
    for task, entries in table.items():
        source = next(iter(entries.values()))["source"].rsplit("/", 1)[-1]
        if source not in expected:
            continue
        section = ledger.split(f'<a id="{task}"></a>')[1].split("<a id=")[0]
        assert expected[source][en] in section
        found.add(source)
    assert found == set(expected)


def test_reject_interchanged_lightning_sources(evidence):
    config, results, table = evidence
    batch = next(batch for batch in results["l1_retests"]
                 if any(run["mode"] == "synthetic_mnist" for run in batch["runs"]))
    run = next(run for run in batch["runs"] if run["mode"] == "synthetic_mnist")
    run["mode"] = "tensorboard_cpu"
    with pytest.raises(ValueError, match="scope"):
        l1_retest.index(batch, config, table)


def test_coverage_does_not_combine_revisions_or_count_tasks_twice():
    devices = ("cpu", "cuda")
    table = {name: {(device, "jittor"): {"status": status} for device in devices}
             for name, status in (("new", "failed"), ("old", "passed"))}
    ok = {"outcomes": {"torch": {"status": "passed"}, "jittor": {"status": "passed"}}}
    cpu = {("new", "cpu"): {"representative": ok}}
    cuda = {("new", "cuda"): {"representative": ok}}
    revisions = {"a": cpu, "b": cuda}
    assert l1_retest.coverage(revisions, table) == ({"old"}, set())
    both = {(name, device): {"representative": ok} for name in table for device in devices}
    revisions.update(c=both, d=both)
    assert l1_retest.coverage(revisions, table) == ({"old", "new"}, {"new"})


@pytest.mark.parametrize("en", [False, True])
def test_coverage_matches_evidence_and_pages(evidence, en):
    config, results, table = evidence
    revisions = l1_retest.index_revisions(results, config, table)
    completed, added = l1_retest.coverage(revisions, table)
    assert len(completed) == 111 and len(added) == 14
    readme = (ROOT / ("README.en.md" if en else "README.md")).read_text(encoding="utf-8")
    for text in (*render(config, results, en), readme):
        assert f"{len(completed)}/{len(table)}" in text
        assert "100/131" in text


@pytest.mark.parametrize("en", [False, True])
def test_pinned_retest_identifies_only_the_measured_device(evidence, en):
    config, results, _ = evidence
    support, validation = render(config, results, en)
    revision = config["core_commit"]
    batch, = [b for b in results["l1_retests"] if b["core_commit"] == revision]
    selected = {(r["task_id"], r["device"]) for r in batch["runs"]}
    label = ("Pinned " if en else "锁定版 ") + revision[:8]
    for task in tasks(config)[1:]:
        key = task["id"]
        row, = [line for line in support.splitlines() if f"#{key})" in line]
        section = validation.split(f'id="{key}"')[1].split("<a id=")[0]
        for device, cell in zip(("CPU", "CUDA", "ROCm", "Ascend"), row.split("|")[2:6], strict=True):
            measured = (key, device.lower()) in selected
            assert (label in cell) == measured
            if measured:
                line, = [line for line in section.splitlines() if line.startswith(f"| {device} |")]
                assert label in line
                assert ("Pinned build and other configurations" if en else "锁定版及其他配置") not in line
