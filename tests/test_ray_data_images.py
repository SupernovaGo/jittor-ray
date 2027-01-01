import hashlib
import json

import pytest

from examples import ray_data_images as demo


def test_roundtrip_loads_classes_without_running_the_example(tmp_path, monkeypatch):
    path = tmp_path / "source.py"
    path.write_text("class ImageDatasource: pass\nclass ImageDatasink: pass\nraise RuntimeError()\n")
    with pytest.raises(ValueError, match="original Ray"):
        demo.selected_code(path, "roundtrip")
    monkeypatch.setitem(demo.DIGESTS, "roundtrip", hashlib.sha256(path.read_bytes()).hexdigest())
    scope = {}
    exec(demo.selected_code(path, "roundtrip"), scope)
    assert {"ImageDatasource", "ImageDatasink"} <= scope.keys()


def test_classifier_uses_only_selected_cell(tmp_path, monkeypatch):
    path = tmp_path / "example.ipynb"
    cells = [{"source": ["raise RuntimeError()"]}] * 18 + [{"source": ["class ImageClassifier: pass"]}]
    path.write_text(json.dumps({"cells": cells}))
    with pytest.raises(ValueError, match="original Ray"):
        demo.selected_code(path, "classify")
    monkeypatch.setitem(demo.DIGESTS, "classify", hashlib.sha256(path.read_bytes()).hexdigest())
    scope = {}
    exec(demo.selected_code(path, "classify"), scope)
    assert "ImageClassifier" in scope


def test_image_comparison_keeps_multiplicity():
    a, b = memoryview(b"ab"), memoryview(b"ac")
    demo.check_images([a, a, b], [a, b, a])
    for altered in [[a, b], [b, a, b]]:
        with pytest.raises(RuntimeError, match="Image contents"):
            demo.check_images([a, a, b], altered)
