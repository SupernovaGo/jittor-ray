"""The offline actor must leave torchvision intact, including on errors."""

import json
from hashlib import sha256
from types import SimpleNamespace

import pytest

from examples import ray_data_detection as demo


def test_notebook_digest_before_cell_selection(tmp_path, monkeypatch):
    path = tmp_path / "example.ipynb"
    path.write_text(json.dumps({"cells": [{"source": [str(i)]} for i in range(22)]}))
    with pytest.raises(ValueError, match="original Ray"):
        demo.read_cells(path)
    monkeypatch.setattr(demo, "NOTEBOOK_SHA256", sha256(path.read_bytes()).hexdigest())
    assert demo.read_cells(path) == ["16", "21"]


def test_detection_bindings_are_scoped():
    boxes = SimpleNamespace(nms=1, batched_nms=2)
    poolers = SimpleNamespace(roi_align=3)
    vision = SimpleNamespace(nms=4, batched_nms=5, roi_align=6)
    with demo.detection_ops(boxes, poolers, vision):
        assert (boxes.nms, boxes.batched_nms, poolers.roi_align) == (4, 5, 6)
    assert (boxes.nms, boxes.batched_nms, poolers.roi_align) == (1, 2, 3)
    with pytest.raises(RuntimeError, match="inference"):
        with demo.detection_ops(boxes, poolers, vision):
            raise RuntimeError("inference")
    assert (boxes.nms, boxes.batched_nms, poolers.roi_align) == (1, 2, 3)
    del vision.roi_align
    with pytest.raises(AttributeError):
        with demo.detection_ops(boxes, poolers, vision):
            pytest.fail("Incomplete adapter entered")
    assert (boxes.nms, boxes.batched_nms, poolers.roi_align) == (1, 2, 3)


def test_installed_detection_context(monkeypatch, tmp_path):
    import sys
    from jittor_ray.vision import detection_ops

    boxes = SimpleNamespace(nms=1, batched_nms=2)
    poolers = SimpleNamespace(roi_align=3)
    vision = SimpleNamespace(nms=4, batched_nms=5, roi_align=6)
    path = str(tmp_path / "torchvision/__init__.py")
    monkeypatch.setenv("VISION_SOURCE", str(tmp_path))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(_torch_compat_install_context=True))
    monkeypatch.setitem(sys.modules, "torchvision", SimpleNamespace(__file__=path))
    monkeypatch.setitem(sys.modules, "torchvision.ops", SimpleNamespace(boxes=boxes, poolers=poolers))
    monkeypatch.setitem(sys.modules, "jittor.compat.torch", SimpleNamespace(vision=vision))
    with detection_ops():
        with detection_ops():
            assert (boxes.nms, boxes.batched_nms, poolers.roi_align) == (4, 5, 6)
        assert boxes.nms == 4
    assert (boxes.nms, boxes.batched_nms, poolers.roi_align) == (1, 2, 3)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    with pytest.raises(RuntimeError, match="shim"):
        with detection_ops():
            pytest.fail("Native PyTorch should not be patched")
    assert boxes.nms == 1
