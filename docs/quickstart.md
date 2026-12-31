# 安装与运行

[English](quickstart.en.md)

分别准备 Jittor 与原生 PyTorch 环境。Jittor 需要 C++ 编译器和完整的 Python 开发头文件。

```bash
export STATE="${XDG_STATE_HOME:-$HOME/.local/state}/jittor-ray"
python3.11 -m venv "$STATE/candidate"
source "$STATE/candidate/bin/activate"
python -m pip install -r requirements.txt
export JITTOR_SOURCE_ROOT="$STATE/jittor-source"
git clone https://github.com/Jittor/jittor.git "$JITTOR_SOURCE_ROOT"
git -C "$JITTOR_SOURCE_ROOT" checkout 92efde5bfc62848c13f9512ad85567c223f8bb7d
python -m pip install "$JITTOR_SOURCE_ROOT" "$JITTOR_SOURCE_ROOT/compat"
export JITTOR_HOME="$STATE/cache/candidate"
export JT_BACKEND=cpu JT_USE_CUDA=0 use_cuda=0 CUDA_VISIBLE_DEVICES=""
export JT_BUILD_USE_MPI=0 JT_BUILD_USE_NCCL=0 JT_BUILD_USE_MKL=0 JT_BUILD_USE_CUTT=0
export JT_BUILD_NVCC_PATH="" nvcc_path="" DISABLE_MULTIPROCESSING=1 JT_USE_PARALLEL_OP_COMPILER=0
export JITTOR_TORCH_SHIM=1
python -m jittor.compat.shim.deploy --target "$STATE/shim"
python -m jittor.compat.shim.deploy --check --target "$STATE/shim"
export PYTHONPATH="$STATE/shim"
python examples/offline_training.py --backend jittor --output "$STATE/candidate.json"
```

运行器校验候选框架来自这一干净源码提交。

```bash
unset PYTHONPATH JITTOR_TORCH_SHIM JITTOR_SOURCE_ROOT
export JITTOR_HOME="$STATE/cache/oracle"
python3.11 -m venv "$STATE/oracle"
source "$STATE/oracle/bin/activate"
python -m pip install -r requirements.txt
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python examples/offline_training.py --backend torch --output "$STATE/oracle.json"
python tools/compare.py --candidate "$STATE/candidate.json" --oracle "$STATE/oracle.json" --output "$STATE/comparison.json"
```

内置任务使用 CPU 及固定 float32 权重/输入。原始观测、缓存与报告放在 `$STATE`，每次运行使用新的输出文件。GPU 任务需要相应平台 SDK 和独立验收。

## 在 Ray 训练进程中使用 FashionMNIST

分布式训练入门和图像分类复测使用 Jittor `2f78cfaa`。将 `VISION_SOURCE` 设为各训练进程均可读取的 [torchvision 源码根目录](https://github.com/pytorch/vision/tree/4260301135e34180d865426765487113f84e7707)，其下应有 `torchvision/`。复测使用该提交的 Windows 检出副本，换行符为 CRLF。

在 Jittor 环境中先导入 Torch 兼容层，再选择视觉库。对每个会导入 torchvision 的进程，在第一次导入前执行以下代码。

```python
from pathlib import Path
import os
import sys


def select_vision():
    import torch

    root = Path(os.environ["VISION_SOURCE"]).resolve()
    sys.path.insert(0, str(root))
    try:
        import torchvision
        from torchvision.datasets import FashionMNIST
    finally:
        sys.path.remove(str(root))
    assert Path(torchvision.__file__).resolve() == root / "torchvision/__init__.py"
    assert FashionMNIST.__module__ == "torchvision.datasets.mnist"


select_vision()
```

若示例自行创建训练进程，可在调用示例之前用 `ray.init(runtime_env={"worker_process_setup_hook": select_vision})` 注册初始化函数。复测从本地 FashionMNIST 文件读取数据，保留了训练集的随机打乱。该设置只处理数据集导入。离线目标检测另行绑定了 Jittor 的 NMS、分组 NMS 和 RoIAlign 算子。

## RLlib 的 Torch 激活层配置

Ray 2.48 的部分模型需要一个可无参构造的激活层。当 `relu` 解析到需要输入张量的函数时，可在创建模块前显式选择层名。在已安装 RLlib 的环境中，从仓库根目录运行以下代码。

```python
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from tools.rllib_config import torch_model_config

settings = DefaultModelConfig(fcnet_activation="relu")
spec = RLModuleSpec(model_config=torch_model_config(settings))
assert spec.model_config["fcnet_activation"] == "ReLU"
```

`torch_model_config` 接受字典或 `DefaultModelConfig` 实例，返回浅拷贝的字典。只在顶层的 `fcnet_activation`、`conv_activation`、`head_fcnet_activation`、`hidden_layer_activation`、`feature_net_activation`、`inverse_net_activation` 和 `forward_net_activation` 中将 `relu`、`elu`、`silu` 转成 `ReLU`、`ELU`、`SiLU`。保留自定义对象和原配置。验收时单独记录显式配置与默认配置。

## Lightning 与 TensorBoard

[运行示例](../examples/lightning_tensorboard.py)在两个 CPU 训练进程中执行 Ray 的原始训练脚本，共 5 个 epoch。脚本使用临时目录，结束后清理日志。

从仓库根目录在单独的 CPU 环境中执行。确保已安装 Torch 依赖并完成上文的兼容层设置。启动器在主进程和 Ray 训练进程导入 Lightning 前调用 `torch.compat_report_torch_api_version(True)`，供 Lightning 选择对应的 Torch API。设置仅用于本次运行的 Jittor 进程。使用独立原生环境对照时改为 `--backend torch`，原生环境不会调用该接口。

```bash
python -m pip install pytorch-lightning==2.2.5 torchmetrics==0.11.4 tensorboard==2.19.0
export CUDA_VISIBLE_DEVICES="" RAY_TRAIN_V2_ENABLED=0
tracking="$STATE/ray-examples/experiment_tracking"
mkdir -p "$tracking"
for name in lightning_exp_tracking_tensorboard.py lightning_exp_tracking_model_dl.py; do
    curl -fL "https://raw.githubusercontent.com/ray-project/ray/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/$name" -o "$tracking/$name"
done
python examples/lightning_tensorboard.py --backend jittor --directory "$tracking"
```

[官方示例](upstream-guide.md) · [测试](testing.md)
