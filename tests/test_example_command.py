"""Validate published example arguments against the Ray source inventory."""

import hashlib
import shlex
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from example_command import command, commands


def test_catalog():
    index = commands()
    assert index
    for (source, device), (digest, args, setup) in index.items():
        assert len(bytes.fromhex(digest)) == 32
        assert source.endswith(".py") and not Path(source).is_absolute()
        assert device in ("cpu", "cuda")
        assert setup in ("", "serve", "external", "cupy-2gpu")
        assert all(arg.startswith("--") for arg in args)
    tune = "python/ray/tune/examples/tune_basic_example.py"
    assert index[tune, "cpu"][1] == ["--smoke-test"]
    assert index["python/ray/tune/examples/ax_example.py", "cpu"][1] == ["--smoke-test"]
    migration = "rllib/examples/rl_modules/migrate_modelv2_to_new_api_stack_by_config.py"
    assert index[migration, "cpu"][1] == []


def test_source_digest_and_quoting(tmp_path):
    name = "my example.py"
    path = tmp_path / name
    path.write_bytes(b"example")
    record = hashlib.sha256(b"example").hexdigest(), ["--test=x y"], ""
    assert shlex.split(command(tmp_path, name, record)) == ["python", str(path), "--test=x y"]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        command(tmp_path, name, record)


def test_installed_commands_match_all_device_records(tmp_path, capsys):
    from jittor_ray._examples import EXAMPLES, SOURCE_SHA256
    from jittor_ray.cli import find

    index = commands()
    records = {(path, device): (SOURCE_SHA256[path], shlex.split(args[0]), args[1])
               for _, _, path, _, _, devices in EXAMPLES.values()
               for device, args in devices.items() if args is not None}
    assert records == index
    assert set(SOURCE_SHA256) == {path for path, _ in index}
    path, device = next(iter(index))
    source = tmp_path / path
    source.parent.mkdir(parents=True)
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        find(path, device, False, tmp_path)
    assert "  python " not in capsys.readouterr().out


def test_find_verified_script(tmp_path, monkeypatch, capsys):
    from jittor_ray._examples import SOURCE_SHA256
    from jittor_ray.cli import find

    name = "python/ray/tune/examples/tune_basic_example.py"
    root = tmp_path / "Ray source"
    path = root / name
    path.parent.mkdir(parents=True)
    path.write_bytes(b"raise SystemExit(1)")
    monkeypatch.setitem(SOURCE_SHA256, name, hashlib.sha256(path.read_bytes()).hexdigest())
    assert find(name, "cpu", True, root) == 1
    lines = capsys.readouterr().out.splitlines()
    assert shlex.split(lines[1]) == ["python", str(path), "--smoke-test"]
    assert "validation.en.md#task-" in lines[-2]
