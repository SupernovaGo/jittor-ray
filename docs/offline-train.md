# 离线训练与调参

[中文](offline-train.md) · [English](offline-train.en.md) · [快速入门](quickstart.md)

使用固定版 Ray 的训练函数，在本地生成样本，避免运行期间下载训练集和预训练权重。三个入口均使用独立进程，结果写入仓库外的新目录。准备依赖和获取脚本仍需网络。

| 入口 | 运行范围 | 检查内容 |
|---|---|---|
| [MNIST 调参](../examples/tune_mnist.py) | 合成灰度图，64 条训练和 32 条测试样本，1 个试验 | 5 次指标报告、设备分配 |
| [分布式回归](../examples/tune_regression.py) | 合成数据代替 S3 输入，2 个训练进程 | 3 轮损失、重新加载模型权重 |
| [Transformers 训练](../examples/train_transformers.py) | 读取原脚本的导入与训练函数，使用小型随机初始化 BERT 和本地词表 | 2 个训练进程、3 步更新、评估指标及检查点文件 |

以下命令使用快速入门中的 CPU 环境。原生对照在独立的 PyTorch 环境中执行，将 `--backend` 设为 `torch`。选择 `--device cuda` 时，使用配置好 CUDA 的环境，去掉 `ACCELERATE_USE_CPU=true`。MNIST 需暴露一张 GPU，回归和 BERT 各需同一节点的两张 GPU。这些小规模配置只检查执行流程。

官方 MNIST 模块会在启动时导入 torchvision。请在原生环境安装与 PyTorch 对应的 torchvision。CPU 命令在禁用 GPU 的环境运行，使用 CUDA 时将 `CUDA_VISIBLE_DEVICES` 设为分配给当前进程的设备。

```bash
mkdir -p "$STATE"
python -m pip install 'ray[data,train,tune]==2.48.0' pillow
run="$(mktemp -d "$STATE/train.XXXXXX")"
python examples/tune_mnist.py --backend jittor --device cpu --output "$run/mnist"
python examples/tune_regression.py --backend jittor --device cpu --output "$run/regression"

python -m pip install transformers==4.46.3 datasets==3.1.0 accelerate==1.1.1 evaluate==0.4.3 safetensors==0.4.5 huggingface-hub==0.26.5 tokenizers==0.20.3
curl -fL https://raw.githubusercontent.com/ray-project/ray/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/transformers/transformers_torch_trainer_basic.py -o "$run/transformers_example.py"
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 ACCELERATE_USE_CPU=true TOKENIZERS_PARALLELISM=false \
python examples/train_transformers.py --backend jittor --device cpu --source "$run/transformers_example.py" --output "$run/bert"
```
