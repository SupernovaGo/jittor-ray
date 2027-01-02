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
from support_matrix import readme_with_coverage, render, render_l1_page, tasks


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
    revisions = l1_retest.index_revisions(results, config, table).values()
    totals = l1_retest.coverage_table(table, revisions, en)
    assert totals in support and totals in ledger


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
        run.pop("measurement_sha256", None)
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


@pytest.mark.parametrize("en", [False, True])
def test_readme_tracks_baseline_and_paired_retests(evidence, en):
    config, results, table = evidence
    name = "README.en.md" if en else "README.md"
    text = (ROOT / name).read_text(encoding="utf-8")
    assert readme_with_coverage(text, table, results, config, en) == text
    assert "| Jittor | 109/129 | 54/63 | 115/142 |" in text
    assert "| Jittor | 93/129 | 42/63 | 97/142 |" in text
    assert "Jittor 104/131" in text and "109/131" in text
    stale = text.replace("115/142", "97/142")
    assert readme_with_coverage(stale, table, results, config, en) == text
    original = readme_with_coverage(text, table, dict(results, l1_retests=[]), config, en)
    assert original.count("| Jittor | 93/129 | 42/63 | 97/142 |") == 2


def test_device_passes_do_not_combine_revisions_or_configurations():
    baseline = {"task": {(dev, role): {"status": "failed", "external": ""}
                         for dev in ("cpu", "cuda") for role in ("jittor", "torch")}}
    ok = {"outcomes": {"jittor": {"status": "passed"}, "torch": {"status": "passed"}}}
    cpu = {("task", "cpu"): {"small": ok}}
    cuda = {("task", "cuda"): {"small": ok}}
    mixed = {**cpu, ("task", "cuda"): {"large": ok}}
    for batches in ([cpu, cuda], [mixed]):
        assert "| Jittor | 1/1 | 1/1 | 0/1 |" in l1_retest.coverage_table(baseline, batches, True)
    both = {**cpu, **cuda}
    assert "| Jittor | 1/1 | 1/1 | 1/1 |" in l1_retest.coverage_table(baseline, [both, both], True)
    failed = {"outcomes": {"jittor": {"status": "passed"}, "torch": {"status": "failed"}}}
    unpaired = {**cpu, ("task", "cuda"): {"small": failed}}
    assert "| Jittor | 1/1 | 0/1 | 0/1 |" in l1_retest.coverage_table(baseline, [unpaired], True)


@pytest.mark.parametrize("en", [False, True])
def test_all_l1_pages_share_totals_and_gaps(evidence, en):
    config, results, table = evidence
    examples = tasks(config)[1:]
    page = render_l1_page(config, results, table, examples, en)
    readme = (ROOT / ("README.en.md" if en else "README.md")).read_text(encoding="utf-8")
    summary = readme.split("<!-- l1-coverage:start -->")[1].split("<!-- l1-coverage:end -->")[0].strip()
    for document in (page, *render(config, results, en)):
        assert document.count(summary) == 1
        assert document.index("115/142") < document.index("97/142")

    sections = page.split("\n## ")
    rows = [line.split("|")[2:-1] for line in sections[1].splitlines() if line.startswith("| ")][1:]
    assert len(rows) == 7
    assert [sum(map(int, col)) for col in zip(*rows)] == [142, 115, 120, 5, 22]
    gaps = [line.split("#")[1].split(")")[0] for line in sections[2].splitlines() if line.startswith("| [")]
    revisions = l1_retest.index_revisions(results, config, table).values()
    completed, _ = l1_retest.paired_passes(table, revisions)
    expected = [key for key, cells in table.items() if l1_baseline.passed(cells, "torch")
                and not l1_baseline.passed(cells, "jittor") and key not in completed]
    assert gaps == expected and len(gaps) == 5

def test_measurement_identity_does_not_replace_paired_results(evidence):
    config, results, table = evidence
    batch = results["l1_retests"][0]
    run = batch["runs"][0]
    run.pop("job")
    run["measurement_sha256"] = "a" * 64
    l1_retest.index(batch, config, table)
    for en in [False, True]:
        detail = l1_retest.details(run, batch["core_commit"], en)[2]
        assert "Slurm" not in detail
        for outcome in run["outcomes"].values():
            assert outcome["artifact_sha256"][:12] in detail
    run["measurement_sha256"] = "bad"
    with pytest.raises(ValueError, match="measurement"):
        l1_retest.index(batch, config, table)

def test_all_passed_examples_have_matching_launch_instructions(evidence, capsys):
    """Check the full set of source/device pairs, including later paired retests."""
    import shlex
    from jittor_ray._examples import EXAMPLES
    from jittor_ray.cli import find

    config, results, table = evidence
    revisions = l1_retest.index_revisions(results, config, table)
    passed = {k for k, cells in table.items() if l1_baseline.passed(cells, "jittor")}
    passed.update(l1_retest.paired_passes(table, revisions.values())[0])
    assert len(passed) == 115
    for task in sorted(passed):
        _, _, source, guide, entry, devices = EXAMPLES[task]
        expected = {d for d, role in table[task] if role == "jittor"}
        assert {r["source"] for r in table[task].values()} == {source}
        assert expected == devices.keys(), task
        if entry.startswith("examples/"):
            assert (ROOT / entry.split()[0]).is_file()
        for device in expected:
            for en in (False, True):
                assert find(source, device, en) == 1
                output = capsys.readouterr().out.splitlines()
                assert source in output[0]
                page = "validation.en.md" if en else "validation.md"
                assert output[-2].endswith(f"{page}#{task}")
                if guide == "rllib-config#activations":
                    assert "JITTOR_RAY_RLLIB_ACTIVATIONS=1" in output[2]
                if devices[device] is not None:
                    assert shlex.split(output[1])[:3] == ["jittor-ray", "find", source]
                    assert '--ray-root "$RAY_ROOT"' in output[1]
                argv = shlex.split(output[1])
                assert "python" in argv or argv[0] == "jittor-ray", (task, device, argv)
                if "--device" in argv:
                    assert argv[argv.index("--device") + 1] == device
                if guide == "rllib-config#activations":
                    assert f"--num-gpus-per-learner={int(device == 'cuda')}" in argv or (
                        device == "cpu" and source.endswith("/offline_rl.py"))
                    assert source.removeprefix("rllib/examples/") in output[1]
                if guide == "offline-train":
                    assert "--output" in argv
                    if entry.endswith("train_transformers.py"):
                        assert "--source" in argv
                        assert ("ACCELERATE_USE_CPU=true" in argv) == (device == "cpu")


def test_final_cpu_retests_preserve_settings(evidence):
    config, results, table = evidence
    batch, = [batch for batch in results["l1_retests"] if batch["core_commit"].startswith("c4d276d9")]
    assert l1_retest.counts(l1_retest.index(batch, config, table), table) == (4, 4)
    modes = {run["mode"]: run for run in batch["runs"]}
    assert modes["explicit_activation"]["return_thresholds"] == [200, 250]
    trial = modes["synthetic_mnist"]["trial_config"]
    assert trial == dict(layer_1=32, layer_2=64, lr=0.001, batch_size=32)
    trial["lr"] = -1
    with pytest.raises(ValueError, match="Lightning"):
        l1_retest.index(batch, config, table)
