"""Check the installed FashionMNIST interface and strict comparison without a cluster."""
import json
from pathlib import Path

import numpy as np
import pytest

from jittor_ray import fashion, fashion_parity as parity
from jittor_ray.cli import find, main
from jittor_ray.versions import CORE_COMMIT


def test_wheel_matches_ray_sources():
    lock = json.loads((Path(__file__).parents[1] / "upstream/lock.json").read_bytes())
    for path, digest in fashion.SOURCES.items():
        assert digest == lock["runtime_payload_sha256"][path]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_quickstart_lookup_and_dispatch(device, monkeypatch, capsys):
    assert find("torch_quick_start.py", device, False) == 1
    text = capsys.readouterr().out
    assert f"jittor-ray fashion --example quickstart --backend jittor --device {device}" in text
    assert "--record" in text
    calls = []
    monkeypatch.setattr(fashion, "run", lambda *args: calls.append(args))
    monkeypatch.setattr("sys.argv", ["jittor-ray", "fashion", "--device", device,
                                    "--backend", "torch", "--record", "run"])
    assert main() == 0
    assert calls == [("torch", device, "quickstart", "run")]


def test_classification_has_its_own_model_and_data(monkeypatch, capsys):
    assert find("torch_fashion_mnist_example.py", "cpu", False) == 1
    assert "--example classification" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["jittor-ray", "fashion", "--example", "classification",
                                    "--device", "cpu", "--backend", "jittor", "--record", "run"])
    calls = []
    monkeypatch.setattr(fashion, "run", lambda *args: calls.append(args))
    assert main() == 0
    assert calls == [("jittor", "cpu", "classification", "run")]
    spec = parity.contract("cpu", "classification")
    assert spec["workers"] == 2 and spec["dropout"] == 0
    assert next(iter(spec["sources"])).endswith("torch_fashion_mnist_example.py")
    assert parity.shapes("classification")["input"] == (16, 1, 28, 28)
    assert parity.shapes("classification")["gradient.linear_relu_stack.6.weight"] == (10, 512)
    assert parity.shapes("quickstart")["input"] == (64, 1, 28, 28)


def identity(backend, device, token):
    spec = parity.contract(device, "quickstart")
    common = dict(backend=backend, python=backend, torch_file=backend, torch_version="2.11.0")
    ranks = {}
    for rank in range(spec["workers"]):
        cuda = device == "cuda"
        placement = f"cuda:{rank}" if cuda else "cpu"
        ranks[str(rank)] = dict(common, rank=rank, world=spec["workers"], hardware="test",
                                device=device, visible="3,7" if cuda else "",
                                gpu=("3", "7")[rank] if cuda else "",
                                fallback_delta=0 if backend == "jittor" else None,
                                placement=dict.fromkeys(parity.shapes("quickstart"), placement))
    return dict(common, contract=spec, ranks=ranks, run_id=token,
                core_commit=CORE_COMMIT if backend == "jittor" else None)


@pytest.mark.parametrize("issue", ["same_gpu", "wrong_index", "fallback", "missing_rank", "version"])
def test_rank_validation(issue):
    run = identity("jittor", "cuda", "a")
    parity.validate_run(run, parity.contract("cuda", "quickstart"), "jittor")
    second = run["ranks"]["1"]
    if issue == "same_gpu":
        second.update(gpu="3", placement=dict.fromkeys(parity.shapes("quickstart"), "cuda:0"))
    elif issue == "wrong_index":
        second["placement"]["output"] = "cuda:0"
    elif issue == "fallback":
        second["fallback_delta"] = 1
    elif issue == "missing_rank":
        del run["ranks"]["1"]
    else:
        run["core_commit"] = "0" * 40
    with pytest.raises(ValueError):
        parity.validate_run(run, parity.contract("cuda", "quickstart"), "jittor")


@pytest.fixture
def recordings(tmp_path, monkeypatch):
    monkeypatch.setattr(parity, "parameters", lambda example: {"w": (2,)})
    fields = ("input", "target", "output", "loss", "input_grad", "parameter.w", "gradient.w", "updated.w")
    monkeypatch.setattr(parity, "shapes", lambda example: dict.fromkeys(fields, (2,)))

    def create(token, edit=None):
        root = tmp_path / token
        root.mkdir()
        info = identity("jittor" if token == "candidate" else "torch", "cuda", token)
        for rank, details in info["ranks"].items():
            arrays = {}
            for step in range(3):
                for key in fields:
                    value = step + 2 if key == "updated.w" else step + 1
                    dtype = np.int64 if key == "target" else np.float32
                    arrays[f"{step}/{key}"] = np.full(2, value, dtype=dtype)
            if edit and rank == "1":
                key, value = edit
                arrays[key][0] = value
            path = root / f"rank-{rank}.npz"
            np.savez(path, **arrays)
            details["sha256"] = parity.sha(path)
        (root / "run.json").write_text(json.dumps(info))
        return root

    return create


@pytest.mark.parametrize("edit,l2,l3", [
    (None, True, True),
    (("0/gradient.w", 9), False, False),
    (("2/updated.w", 5), True, False),
])
def test_report(recordings, tmp_path, edit, l2, l3):
    path = tmp_path / "comparison.json"
    status = parity.compare(recordings("reference"), recordings("repeat"), recordings("candidate", edit), path)
    report = json.loads(path.read_bytes())
    assert (report["l2"], report["l3"]) == (l2, l3)
    assert status == int(not l3)
    if edit:
        assert report["errors"][0]["rank"] == 1


@pytest.mark.parametrize("edit", [("0/input", 0), ("0/parameter.w", 9), ("1/parameter.w", 7),
                                  ("2/loss", np.nan)])
def test_reject_bad_fixture_and_invalid_steps(recordings, tmp_path, edit):
    with pytest.raises(ValueError):
        parity.compare(recordings("reference"), recordings("repeat"), recordings("candidate", edit),
                       tmp_path / "comparison.json")


def test_repeat_needs_independent_recording(recordings, tmp_path):
    import shutil
    root = recordings("reference")
    copy = shutil.copytree(root, tmp_path / "copy")
    with pytest.raises(ValueError, match="Repeated recording"):
        parity.compare(root, copy, recordings("candidate"), tmp_path / "comparison.json")

def test_cannot_compare_different_examples(recordings, tmp_path):
    other = recordings("candidate")
    path = other / "run.json"
    info = json.loads(path.read_bytes())
    info["contract"] = parity.contract("cuda", "classification")
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Run identity"):
        parity.compare(recordings("reference"), recordings("repeat"), other, tmp_path / "comparison.json")
