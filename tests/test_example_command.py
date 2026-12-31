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


def test_source_digest_and_quoting(tmp_path):
    name = "my example.py"
    path = tmp_path / name
    path.write_bytes(b"example")
    record = hashlib.sha256(b"example").hexdigest(), ["--test=x y"], ""
    assert shlex.split(command(tmp_path, name, record)) == ["python", str(path), "--test=x y"]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        command(tmp_path, name, record)
