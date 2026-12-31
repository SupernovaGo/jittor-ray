"""Offline Ray Data inference with the pinned Faster R-CNN notebook cells."""

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

NOTEBOOK_SHA256 = "45b4769cd99d051cacb347cd265280b255cc4bac59280c891224df07428a8304"


def read_cells(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != NOTEBOOK_SHA256:
        raise ValueError("Expected the original Ray 2.48 object detection notebook")
    cells = json.loads(raw)["cells"]
    return ["".join(cells[i]["source"]) for i in (16, 21)]


@contextmanager
def detection_ops(boxes, poolers, vision):
    """Route only the calls used by the single-threaded detection actor."""
    with ExitStack() as stack:
        for module, name in ((boxes, "nms"), (boxes, "batched_nms"), (poolers, "roi_align")):
            stack.enter_context(patch.object(module, name, getattr(vision, name)))
        yield


def run(backend, device, notebook):
    from tools.runtime import verify_sources
    import numpy as np
    import ray.data

    pin = verify_sources()
    if ray.__commit__ != pin["commit"] or ray.__version__ != pin["version"]:
        raise RuntimeError("Ray wheel does not match upstream/lock.json")
    cells = read_cells(notebook)
    gpu = int(device == "cuda")
    candidate = backend == "jittor"
    source = Path(os.environ["VISION_SOURCE"]).resolve() if candidate else None
    cache = Path(os.environ["JITTOR_HOME"]).resolve() if candidate else None

    def load(on_gpu):
        if candidate and not on_gpu:
            os.environ.update(JT_BACKEND="cpu", JT_USE_CUDA="0", use_cuda="0",
                              JT_BUILD_USE_NCCL="0", JT_BUILD_NVCC_PATH="", nvcc_path="")
            if gpu:
                os.environ["JITTOR_HOME"] = str(cache / "cpu-preprocess")
        import torch
        if hasattr(torch, "_torch_compat_install_context") != candidate:
            raise RuntimeError("Unexpected Torch implementation in Ray worker")
        if candidate:
            sys.path.insert(0, str(source))
            try:
                import torchvision
            finally:
                sys.path.pop(0)
            if Path(torchvision.__file__).resolve() != source / "torchvision/__init__.py":
                raise RuntimeError("Worker did not load VISION_SOURCE")
        namespace = {"__name__": "ray_offline_detection"}
        for cell in cells:
            exec(compile(cell, str(notebook), "exec"), namespace)
        return namespace

    class Preprocess:
        def __init__(self):
            self.transform = load(False)["preprocess_image"]

        def __call__(self, row):
            data = self.transform(row)
            if data["transformed"].device.type != "cpu":
                raise RuntimeError("Expected CPU preprocessing")
            data["transformed"] = data["transformed"].numpy()
            return data

    class Detector:
        def __init__(self):
            ns = load(gpu)
            import torch
            ids = ray.get_runtime_context().get_accelerator_ids().get("GPU", [])
            if len(ids) != gpu or bool(torch.cuda.is_available()) != bool(gpu):
                raise RuntimeError("Unexpected GPU allocation in detection worker")
            if candidate:
                import jittor as jt
                self.before = jt.core.backend_fallback_count()
            factory = ns["fasterrcnn_resnet50_fpn_v2"]

            def offline(weights, box_score_thresh):
                return factory(weights=None, weights_backbone=None, min_size=64,
                               max_size=64, box_score_thresh=box_score_thresh)

            ns["fasterrcnn_resnet50_fpn_v2"] = offline
            self.predict = ns["ObjectDetectionModel"]()
            if {p.device.type for p in self.predict.model.parameters()} != {device}:
                raise RuntimeError("Unexpected parameter placement")

        def __call__(self, batch):
            import torch
            with ExitStack() as stack, torch.no_grad():
                if candidate:
                    import jittor as jt
                    from jittor.compat.torch import vision
                    from torchvision.ops import boxes, poolers
                    stack.enter_context(jt.runtime.scope(use_cuda=gpu, backend_fallback="error"))
                    stack.enter_context(detection_ops(boxes, poolers, vision))
                result = self.predict(batch)
            if candidate and jt.core.backend_fallback_count() != self.before:
                raise RuntimeError("Unexpected Jittor backend fallback")
            return result

    images = np.random.default_rng(41).integers(0, 256, (4, 32, 32, 3), dtype=np.uint8)
    ray.init(address="local", num_cpus=4, num_gpus=gpu, include_dashboard=False)
    try:
        data = ray.data.from_items([{"image": im} for im in images], override_num_blocks=2)
        data = data.map(Preprocess, concurrency=1)
        rows = data.map_batches(Detector, batch_size=2, concurrency=1, num_gpus=gpu,
                                batch_format="numpy").take_all()
        if sorted(row["image"].tobytes() for row in rows) != sorted(im.tobytes() for im in images):
            raise RuntimeError("Output images differ from input")
        for row in rows:
            boxes = np.asarray(row["boxes"])
            if boxes.shape != (len(row["labels"]), 4) or not np.isfinite(boxes).all():
                raise RuntimeError("Invalid detection output")
        print(json.dumps(dict(backend=backend, device=device, rows=len(rows),
                              detections=[len(row["boxes"]) for row in rows])))
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("jittor", "torch"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--notebook", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    run(args.backend, args.device, args.notebook)
