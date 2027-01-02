"""Opt-in torchvision helpers for isolated Ray workers using the Jittor Torch shim."""

from contextlib import contextmanager, ExitStack
import os
from pathlib import Path
import sys


def select_vision():
    """Load the configured checkout before the worker first imports torchvision."""
    import torch

    if not hasattr(torch, "_torch_compat_install_context"):
        raise RuntimeError("Expected the Jittor Torch shim")
    if not os.environ.get("VISION_SOURCE"):
        raise RuntimeError("Set VISION_SOURCE to the torchvision source directory")
    source = Path(os.environ["VISION_SOURCE"]).resolve()
    sys.path.insert(0, str(source))
    try:
        import torchvision
    finally:
        sys.path.remove(str(source))
    if (not getattr(torchvision, "__file__", None)
            or Path(torchvision.__file__).resolve() != source / "torchvision/__init__.py"):
        raise RuntimeError("Expected torchvision from VISION_SOURCE in a fresh worker")


@contextmanager
def _bind_ops(boxes, poolers, vision):
    with ExitStack() as stack:
        for module, name in ((boxes, "nms"), (boxes, "batched_nms"), (poolers, "roi_align")):
            old = getattr(module, name)
            replacement = getattr(vision, name)
            stack.callback(setattr, module, name, old)
            setattr(module, name, replacement)
        yield


@contextmanager
def detection_ops():
    """Bind detection operators for a single-threaded worker, only within this scope.

    Call select_vision before importing a torchvision model. The bindings affect
    the worker's modules, so don't overlap calls from threads or async tasks.
    """
    select_vision()
    from jittor.compat.torch import vision
    from torchvision.ops import boxes, poolers

    with _bind_ops(boxes, poolers, vision):
        yield
