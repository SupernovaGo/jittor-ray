"""Check the offline example boundaries without loading a trainer."""

from hashlib import sha256
from types import SimpleNamespace

import pytest

from examples import train_transformers, tune_mnist, tune_regression


def test_transformers_keeps_function_without_starting_driver(tmp_path):
    path = tmp_path / "source.py"
    path.write_text(
        "from math import sqrt\n"
        "def train_func(config):\n"
        "    return sqrt(config['x'])\n"
        "raise AssertionError('unexpected driver execution')\n"
    )
    scope = {}
    exec(train_transformers.load_train_function(path), scope)
    assert scope["train_func"]({"x": 25}) == 5


def test_mnist_checks_wheel_and_source(tmp_path):
    ray = SimpleNamespace(__commit__="pinned", __file__=str(tmp_path / "__init__.py"))
    path = tmp_path / tune_mnist.REL
    path.parent.mkdir(parents=True)
    path.write_bytes(b"source")
    digest = sha256(b"source").hexdigest()
    tune_mnist.verify(ray, "pinned", digest)
    with pytest.raises(RuntimeError):
        tune_mnist.verify(ray, "other", digest)
    path.write_bytes(b"modified")
    with pytest.raises(RuntimeError):
        tune_mnist.verify(ray, "pinned", digest)


@pytest.mark.parametrize("changed", [tune_regression.TUNE_REL, tune_regression.TRAIN_REL])
def test_regression_checks_both_sources(tmp_path, changed):
    ray = SimpleNamespace(__commit__="pinned", __file__=str(tmp_path / "__init__.py"))
    sources = {}
    for name in (tune_regression.TUNE_REL, tune_regression.TRAIN_REL):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        sources[name] = sha256(name.encode()).hexdigest()
    evidence = {"commit": "pinned", "sources": sources}
    tune_regression.verify(ray, evidence)
    (tmp_path / changed).write_bytes(b"changed")
    with pytest.raises(RuntimeError):
        tune_regression.verify(ray, evidence)
