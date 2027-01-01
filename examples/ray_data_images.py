"""Run the Ray Data image source/sink or ViT example with local inputs."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


DIGESTS = {
    "roundtrip": "74800fd8e617f837bf0d54139070bf3a1417a9d0d605370b4786d1bbc3c51bcb",
    "classify": "dc75bd45cb90835cd36a973d5e2c1ade0a0fa3eef8b91adddb29e27b4ecb2aa1",
}


def selected_code(source, example):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGESTS[example]:
        raise ValueError("Expected the original Ray 2.48 example")
    if example == "classify":
        return compile("".join(json.loads(raw)["cells"][18]["source"]), str(source), "exec")
    # Only load the original class definitions and their imports. The module
    # also runs a remote read and writes to a fixed directory at import time.
    tree = ast.parse(raw)
    tree.body = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.ClassDef))]
    return compile(tree, str(source), "exec")


def check_images(images, outputs):
    if sorted(im.tobytes() for im in images) != sorted(im.tobytes() for im in outputs):
        raise RuntimeError("Image contents changed")


def roundtrip(scope, images):
    import ray.data
    from PIL import Image

    with TemporaryDirectory() as directory:
        folder = Path(directory)
        inputs = folder / "images"
        inputs.mkdir()
        for i, image in enumerate(images):
            Image.fromarray(image).save(inputs / f"{i}.png")
        data = ray.data.read_datasource(scope["ImageDatasource"](str(inputs), mode="RGB"))
        output = folder / "copy"
        data.write_datasink(scope["ImageDatasink"](str(output), column="image", file_format="png"))
        recovered = []
        for path in output.rglob("*.png"):
            with Image.open(path) as image:
                recovered.append(image.copy())
        check_images(images, recovered)


def classify(scope, images, backend, device):
    import math
    import ray.data

    gpu = int(device == "cuda")

    def local_pipeline(task, **options):
        import torch
        from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor, pipeline

        if hasattr(torch, "_torch_compat_install_context") != (backend == "jittor"):
            raise RuntimeError("Unexpected Torch implementation in the Ray actor")
        if len(ray.get_runtime_context().get_accelerator_ids().get("GPU", [])) != gpu:
            raise RuntimeError("Unexpected actor GPU assignment")
        torch.manual_seed(41)
        model = ViTForImageClassification(ViTConfig(
            image_size=32, patch_size=8, hidden_size=32, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=64, num_labels=3,
        ))
        predictor = pipeline(task, model=model.eval(), framework="pt", device=options["device"],
                             image_processor=ViTImageProcessor(size={"height": 32, "width": 32}))
        if next(predictor.model.parameters()).device.type != device:
            raise RuntimeError("Model is on the wrong device")

        def predict(*args, **kwargs):
            if backend == "torch":
                return predictor(*args, **kwargs)
            import jittor as jt

            before = jt.core.backend_fallback_count()
            with jt.runtime.scope(use_cuda=gpu, backend_fallback="error"):
                result = predictor(*args, **kwargs)
            if jt.core.backend_fallback_count() != before:
                raise RuntimeError("Unexpected backend fallback")
            return result

        return predict

    scope.update(pipeline=local_pipeline, BATCH_SIZE=2, DEVICE=0 if gpu else -1)
    data = ray.data.from_items([{"image": im} for im in images], override_num_blocks=2)
    rows = data.map_batches(scope["ImageClassifier"], batch_size=2, concurrency=1,
                            num_gpus=gpu, batch_format="numpy").take_all()
    check_images(images, [row["image"] for row in rows])
    for row in rows:
        score = float(row["score"])
        if not row["label"] or not math.isfinite(score) or not 0 <= score <= 1:
            raise RuntimeError("Invalid image prediction")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=DIGESTS)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--backend", required=True, choices=("jittor", "torch"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.example == "roundtrip" and args.device != "cpu":
        parser.error("Image file roundtrip only uses CPU")
    from tools.runtime import verify_sources
    import numpy as np
    import ray
    import torch

    pin = verify_sources()
    if ray.__commit__ != pin["commit"] or ray.__version__ != pin["version"]:
        raise RuntimeError("Ray wheel differs from upstream/lock.json")
    if hasattr(torch, "_torch_compat_install_context") != (args.backend == "jittor"):
        raise RuntimeError("Unexpected Torch implementation")
    code = selected_code(args.source, args.example)
    rng = np.random.default_rng(41)
    images = [rng.integers(0, 256, (32, 32, 3), dtype=np.uint8) for _ in range(4)]
    scope = {"__name__": "local_ray_images"}
    ray.init(address="local", num_cpus=4, num_gpus=int(args.device == "cuda"), include_dashboard=False)
    try:
        exec(code, scope)
        if args.example == "roundtrip":
            roundtrip(scope, images)
        else:
            classify(scope, images, args.backend, args.device)
        print(json.dumps(dict(example=args.example, backend=args.backend,
                              device=args.device, rows=len(images))))
    finally:
        ray.shutdown()


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
