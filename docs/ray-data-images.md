# Ray Data 图片读写与分类

[中文](ray-data-images.md) · [English](ray-data-images.en.md)

在[快速入门](quickstart.md)的独立 CPU 环境中，从仓库根目录执行。安装依赖与获取固定版 Ray 源码需要联网，示例运行时使用四张本地生成的 RGB 图片，无需 S3 或预训练权重。

- `roundtrip` 只加载官方数据源和写入类及其导入语句。在临时目录写入 PNG 后，逐张比较完整像素内容，允许顺序变化。
- `classify` 执行官方笔记本中定义分类器的单元格。使用随机初始化的小型 ViT，单个 Ray Actor 每批处理两张图片。检查设备、图片内容、标签与分数范围。结果不代表预训练模型精度。

在独立的原生环境中将 `--backend jittor` 改为 `--backend torch`。分类还可在配置好 CUDA 的环境中使用 `--device cuda`，需一张可见的 GPU。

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
