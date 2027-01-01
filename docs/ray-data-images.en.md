# Ray Data image roundtrip and classification

[中文](ray-data-images.md) · [English](ray-data-images.en.md)

Run from the repository root in the isolated CPU environment from the [quickstart](quickstart.en.md). Installing dependencies and retrieving the pinned Ray files require network access. Both examples use four locally generated RGB images without S3 or pretrained weights.

- `roundtrip` loads the official source and sink classes and their imports. It writes PNG files to a temporary directory and compares all pixel bytes regardless of output order.
- `classify` runs the notebook cell that defines the classifier. One Ray actor runs a small randomly initialized ViT in batches of two. It checks device placement, image contents, labels and score ranges. This run does not measure pretrained model accuracy.

Use `--backend torch` in a separate native PyTorch environment. For classification with `--device cuda`, configure CUDA and expose one GPU.

```bash
mkdir -p "$STATE"
images="$(mktemp -d "$STATE/images.XXXXXX")"
base="https://raw.githubusercontent.com/ray-project/ray/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data"
python -m pip install 'ray[data]==2.48.0' pillow
curl -fL "$base/doc_code/custom_datasource_example.py" -o "$images/source.py"
python examples/ray_data_images.py roundtrip --backend jittor --source "$images/source.py"

python -m pip install transformers==4.46.3 huggingface-hub==0.26.5 tokenizers==0.20.3
curl -fL "$base/examples/huggingface_vit_batch_prediction.ipynb" -o "$images/vit.ipynb"
HF_HUB_OFFLINE=1 python examples/ray_data_images.py classify --backend jittor --source "$images/vit.ipynb" --device cpu
```
