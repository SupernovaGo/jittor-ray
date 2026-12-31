"""Check the driver and worker setup without importing either framework."""

import sys
from types import SimpleNamespace

import pytest

from examples import lightning_tensorboard as demo


@pytest.mark.parametrize("backend", ["jittor", "torch"])
def test_configure_requires_matching_runtime(monkeypatch, backend):
    calls = []
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    if backend == "jittor":
        torch._torch_compat_install_context = object()
        torch.compat_report_torch_api_version = calls.append
    monkeypatch.setitem(sys.modules, "torch", torch)
    with pytest.raises(RuntimeError, match="implementation"):
        demo.configure("torch" if backend == "jittor" else "jittor")
    assert not calls
    demo.configure(backend)
    assert calls == ([True] if backend == "jittor" else [])
    torch.cuda.is_available = lambda: True
    with pytest.raises(RuntimeError, match="CPU-only"):
        demo.configure(backend)


def test_modified_example_is_rejected(tmp_path):
    (tmp_path / demo.SCRIPT).write_text("raise AssertionError")
    with pytest.raises(ValueError, match="original Ray"):
        demo.verify_example(tmp_path)
