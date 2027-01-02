"""The public recipes must cover real source/device combinations and fail closed."""

import json
from pathlib import Path

import pytest

from tools.runtime import ROOT, verify_sources
from tools.training.__main__ import catalog, commands, runner
from tools.training.common import copy_fixture, profile
from tools.training.policies import TARGETS


def test_every_selected_training_slice_has_one_route(tmp_path):
    cfg = verify_sources()
    rows = json.loads((ROOT / "support/results.json").read_bytes())["training"]["records"]
    intended = {
        (r["source"], r["device"], r["dtype"])
        for r in rows
        if r["checkpoint"] != "save_failed" and r["dtype"] != "float16"
    }
    actual = set()
    for name, row, core in catalog():
        key = row["source"], row["device"], row["dtype"]
        assert key in intended and key not in actual
        assert name == Path(row["source"]).stem and row["source"] in cfg["examples"]
        assert core == row.get("core_commit", cfg["core_commit"])
        actual.add(key)
        for role in ("torch", "torch-repeat", "jittor", "compare"):
            stages = commands(row, role, tmp_path, tmp_path / "ray", tmp_path / "data")
            for module, *args in stages:
                assert (ROOT / "tools" / Path(*module.split("."))).with_suffix(".py").is_file()
                assert any(str(tmp_path / name / row["device"] / row["dtype"]) in str(a) for a in args)
                if role == "jittor":
                    assert "jittor" in args
                if role == "compare" and runner(row) in ("train", "tune"):
                    assert len(stages) == 2 and "--repeat" in stages[0]
    assert actual == intended
    assert set(TARGETS) <= {Path(s).stem for s, _, _ in actual}


def test_native_reference_variant_is_explicit(tmp_path):
    case = "migrate_modelv2_to_new_api_stack_by_config"
    row = profile(case, "cpu", "float32")
    assert row["reference_onednn"] is False
    with pytest.raises(ValueError):
        profile(case, "cuda", "float32")
    with pytest.raises(ValueError):
        commands(row, "jittor", tmp_path)


def test_fp64_reuses_native_inputs_only(tmp_path):
    from tools.fashion_parity import sha

    case = "custom_lstm_rl_module"
    row = profile(case, "cpu", "float64")
    (stage,) = commands(row, "torch", tmp_path, tmp_path / "ray")
    assert stage[-2:] == ["--fp32-reference", tmp_path / case / "cpu/float32/torch"]
    left, right = tmp_path / "reference", tmp_path / "new"
    left.mkdir()
    right.mkdir()
    names = ("experience.json", "experience.npz")
    for name in (*names, "trace.npz"):
        (left / name).write_bytes(name.encode())
    spec = dict(
        case=case,
        device="cpu",
        dtype="float32",
        digest=row["source_sha256"],
        ray_commit="ray",
        seed=2026,
        algo="ppo",
        batch=64,
    )
    meta = dict(role="torch", spec=spec, fixture=[sha(left / n) for n in names])
    (left / "run.json").write_text(json.dumps(meta))
    copy_fixture(left, right, dict(spec, dtype="float64"))
    assert {p.name for p in right.iterdir()} == set(names)
    with pytest.raises(ValueError, match="device"):
        copy_fixture(left, right, dict(spec, device="cuda"))
    (left / names[0]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed"):
        copy_fixture(left, right, spec)


def test_update_drift_does_not_erase_backward_result():
    import numpy as np
    from tools.training.rl_compare import compare

    info = dict(spec={}, fixture=[], module="policy", hardware="cpu", python="torch", torch_file="torch")
    jt = dict(info, python="jittor", torch_file="shim")
    rows = [{"gradient/w": np.ones(1), "updated/w": np.ones(1)} for _ in range(3)]
    other = [dict(row) for row in rows]
    other[0]["updated/w"] = np.zeros(1)
    result = compare((jt, other), (info, rows), False)
    assert result["first"] and not result["three"]
    other[0]["gradient/w"] = np.zeros(1)
    assert not compare((jt, other), (info, rows), False)["first"]
    with pytest.raises(ValueError, match="isolation"):
        compare((info, other), (info, rows), False)
    other[0]["gradient/w"] = np.array([float("nan")])
    with pytest.raises(ValueError, match="Non-finite"):
        compare((jt, other), (info, rows), False)


def test_short_fragment_does_not_invent_an_episode_return():
    from tools.training.iterations import episode_metrics

    assert episode_metrics({"num_episodes": 0}) == {"env_runners/num_episodes": 0}
    with pytest.raises(ValueError, match="without returns"):
        episode_metrics({"num_episodes": 1})
    metrics = episode_metrics({"num_episodes": 1, "episode_return_mean": 0.0})
    assert metrics["env_runners/episode_return_mean"] == 0.0


def test_trial_requires_three_connected_updates():
    import numpy as np

    from tools.training.trial import validate

    data = {}
    for i in range(3):
        for key in ("input", "output", "grad/input", "loss"):
            data[f"{i}/{key}"] = np.ones(1, dtype=np.float32)
        data[f"{i}/label"] = np.zeros(1, dtype=np.int64)
        for n in range(6):
            for key, value in (("weight", i), ("grad", 1), ("updated", i + 1)):
                data[f"{i}/{key}/{n}"] = np.array([value], dtype=np.float32)
    validate(data, "float32")
    with pytest.raises(ValueError, match="dtype"):
        validate(data, "float64")
    data["2/weight/4"][0] = 0
    with pytest.raises(ValueError, match="continuity"):
        validate(data, "float32")


def test_curiosity_replay_reuses_only_verified_episodes(tmp_path):
    from tools.fashion_parity import sha

    src, dst = tmp_path / "native", tmp_path / "other"
    src.mkdir()
    dst.mkdir()
    case = "euclidian_distance_based_curiosity"
    cfg = profile(case, "cpu", "float32")
    spec = dict(case=case, digest=cfg["source_sha256"], ray_commit="ray", device="cpu",
                dtype="float32", seed=2026, algo="ppo", batch=cfg["batch"])
    inputs = ("experience.json", "experience.npz")
    for name in (*inputs, "episodes.pkl"):
        (src / name).write_bytes(name.encode())
    meta = dict(role="torch", spec=spec, fixture=[sha(src / n) for n in inputs],
                episodes_sha=sha(src / "episodes.pkl"))
    (src / "run.json").write_text(json.dumps(meta))
    copy_fixture(src, dst, dict(spec, dtype="float64"))
    assert sha(dst / "episodes.pkl") == meta["episodes_sha"]
    (src / "episodes.pkl").write_bytes(b"other")
    with pytest.raises(ValueError, match="episodes"):
        copy_fixture(src, dst, dict(spec, dtype="float64"))


def test_catalog_prefers_seeded_trials_without_hiding_earlier_measurements():
    case = "euclidian_distance_based_curiosity"
    baseline = profile(case, "cpu", "float32")
    replay = profile(case, "cpu", "float64")
    assert baseline["rollout"] == replay["rollout"] == "seeded"
    assert baseline["fixture_sha256"] == replay["fixture_sha256"]
    assert not baseline["trajectory_passed"] and replay["trajectory_passed"]
    rows = json.loads((ROOT / "support/results.json").read_bytes())["training"]["records"]
    assert any(r["source"] == baseline["source"] and r["device"] == "cpu"
               and "rollout" not in r and r["trajectory_passed"] for r in rows)
    with pytest.raises(ValueError, match="Unknown"):
        profile("custom_gym_env", "cpu", "float64")
