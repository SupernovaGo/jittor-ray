"""Check FashionMNIST source selection without Ray or a dataset download."""

import hashlib
import sys
from types import SimpleNamespace

import pytest

from examples.train_fashion_mnist import example_path, select_vision


@pytest.mark.parametrize("example,name", [
    ("quickstart", "torch_quick_start"),
    ("classification", "torch_fashion_mnist_example"),
])
def test_check_wheel_source(tmp_path, example, name):
    rel = f"train/examples/pytorch/{name}.py"
    path = tmp_path / rel
    path.parent.mkdir(parents=True)
    path.write_bytes(b"example")
    pin = {"runtime_payload_sha256": {rel: hashlib.sha256(b"example").hexdigest()}}
    assert example_path(tmp_path, pin, example) == path
    path.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="pinned version"):
        example_path(tmp_path, pin, example)


def test_worker_rejects_placeholder_and_restores_path(monkeypatch, tmp_path):
    monkeypatch.setenv("VISION_SOURCE", str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(_torch_compat_install_context=True))
    module = SimpleNamespace(__file__=str(tmp_path / "torchvision/__init__.py"))
    dataset = SimpleNamespace(__module__="placeholder")
    monkeypatch.setitem(sys.modules, "torchvision", module)
    monkeypatch.setitem(sys.modules, "torchvision.datasets", SimpleNamespace(FashionMNIST=dataset))
    before = sys.path[:]
    with pytest.raises(RuntimeError, match="VISION_SOURCE"):
        select_vision()
    assert sys.path == before
    dataset.__module__ = "torchvision.datasets.mnist"
    select_vision()
    assert sys.path == before
    module.__file__ = str(tmp_path / "other/__init__.py")
    with pytest.raises(RuntimeError, match="VISION_SOURCE"):
        select_vision()
    assert sys.path == before
