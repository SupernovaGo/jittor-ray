# 安装与运行

[English](quickstart.en.md)

[Ray Data 图片读写与分类](ray-data-images.md)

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
python -m pip install --no-deps .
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
python -m pip install --no-deps .
python examples/offline_training.py --backend torch --output "$STATE/oracle.json"
python tools/compare.py --candidate "$STATE/candidate.json" --oracle "$STATE/oracle.json" --output "$STATE/comparison.json"
```

内置任务使用 CPU 及固定 float32 权重/输入。原始观测、缓存与报告放在 `$STATE`，每次运行使用新的输出文件。GPU 任务需要相应平台 SDK 和独立验收。

## 环境检查与任务查询

在仓库根目录执行上面的安装命令。它先安装固定依赖，再用 `--no-deps` 安装集成包，保留已准备好的环境。在新环境中也可用 `python -m pip install .` 安装固定依赖，随后仍需按上面的步骤部署并启用兼容前端。原生 PyTorch 对照使用独立环境。

```bash
jittor-ray doctor
jittor-ray doctor --runtime
jittor-ray find action_masking_rl_module.py
jittor-ray find 生成结果流式服务 --device cuda
```

第一条检查安装元数据，不编译 Jittor。第二条导入 Torch，核对 Ray 版本、提交及当前前端。如果启用了 RLlib 适配，还会检查其是否生效。请在目标作业内执行，设备和实际训练情况另按[测试说明](testing.md)检查。

`find` 按任务名和源码路径查询。先按链接准备环境、路径变量和工作目录，再执行输出的命令。安装包包含查询索引、适配代码和 FashionMNIST 启动器。以 `examples/` 或 `tools/` 开头的路径需要 jittor-ray 源码目录。对于[参数表中的脚本](upstream-guide.md#arguments)，给 `find` 加上 `--ray-root "$RAY_ROOT"` 即可校验 Ray 源文件、打印启动命令，无需 jittor-ray 源码目录。未安装时也可在仓库根目录用 `python -m jittor_ray.cli find` 查询。

<a id="fashion"></a>

## 用安装包运行 FashionMNIST

普通训练只需要一个环境。对比结果时，按本页开头的步骤分别准备 Jittor、原生 PyTorch 两个环境，安装同一份 jittor-ray。以下命令在 Linux 单机上运行，预留 8 个 CPU。普通训练可以在仓库目录外运行。

| 示例 | 普通训练 | 三步对照 |
|---|---|---|
| `quickstart` 分布式训练入门 | CPU 执行 Ray 原脚本，含单进程和 4 进程训练。CUDA 用两个进程调用原分布式训练函数 | 每进程 64 张图，CPU 4 进程，CUDA 2 进程 |
| `classification` 图像分类 | 调用原训练函数，两个进程各用 64 张图一批，训练并评估 1 轮，保留 Dropout | 两个进程各用 16 张图一批，关闭 Dropout，保留带动量的 SGD |

首次运行会下载数据。离线时将解压后的训练和测试图像及标签放到 `/tmp/data/FashionMNIST/raw/`。普通分类训练从 `~/data/FashionMNIST/raw/` 读取。两个录制命令都从 `/tmp/data` 取固定训练样本。作业的临时目录可能随作业结束而清空。

### 环境与普通训练

在上面的 Jittor 环境中设置视觉库源码目录。启动器会在每个训练进程首次导入 torchvision 前选择该源码。自定义脚本也能复用同一函数。

```bash
python -m pip install pillow tqdm filelock
export VISION_SOURCE="$STATE/vision"
if [ ! -d "$VISION_SOURCE" ]; then
    git clone --no-checkout https://github.com/pytorch/vision.git "$VISION_SOURCE"
    git -C "$VISION_SOURCE" checkout 4260301135e34180d865426765487113f84e7707
fi
test "$(git -C "$VISION_SOURCE" rev-parse HEAD)" = 4260301135e34180d865426765487113f84e7707 || exit 1
```

```python
import ray
from jittor_ray.fashion import select_vision

select_vision()
ray.init(runtime_env={"worker_process_setup_hook": select_vision})
```

下面以 CPU 为例。换成图像分类时设置 `EXAMPLE=classification`。

```bash
export EXAMPLE=quickstart DEVICE=cpu RAY_TRAIN_V2_ENABLED=0
jittor-ray find torch_quick_start.py --device "$DEVICE"
jittor-ray fashion --example "$EXAMPLE" --backend jittor --device "$DEVICE"
```

在原生环境使用匹配的 torchvision。CPU 版命令如下。CUDA 12.8 环境将索引末尾改为 `cu128`，同时安装对应的 torch 和 torchvision。

```bash
python -m pip install pillow tqdm filelock
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
jittor-ray fashion --example "$EXAMPLE" --backend torch --device "$DEVICE"
```

运行 CUDA 时从获得两张可见 GPU 的新终端开始，保留调度器分配的设备。两个环境都设置 `DEVICE=cuda`。Jittor 环境保留前面的源码、兼容层和视觉库设置，使用独立的 CUDA 缓存，将 CPU 专用设置换成下面的配置。需要可用的 CUDA Toolkit 和 NCCL 开发库，非标准安装还需设置 `JT_BUILD_NCCL_INCLUDE_PATH` 和 `JT_BUILD_NCCL_LIB_PATH`。

```bash
export DEVICE=cuda JT_BACKEND=cuda JT_USE_CUDA=1 use_cuda=1
export JITTOR_HOME="$STATE/cache/candidate-cuda"
export JT_BUILD_USE_NCCL=1 JITTOR_TORCH_DISTRIBUTED_AUTO_INIT=1
export JT_BUILD_NVCC_PATH="$(command -v nvcc)" nvcc_path="$(command -v nvcc)"
```

### 复现 L2 和 L3

对拍工具位于源码仓库的 `tools/` 目录。在同一节点、同一设备配置下，分别从对应版本的 jittor-ray 仓库根目录执行下列命令。两个终端设置相同的 `STATE`、`EXAMPLE`、`DEVICE` 和 `RAY_TRAIN_V2_ENABLED=0`。每次使用新的输出目录。原生环境不要启用 Jittor 兼容层。

**原生 PyTorch 环境，独立运行两次**

```bash
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
OUT="$STATE/$EXAMPLE/$DEVICE"
for role in torch torch-repeat; do
    python -m tools.fashion_record --example "$EXAMPLE" --backend torch --device "$DEVICE" --output "$OUT/$role"
done
```

**Jittor 环境，保留上面的 `JITTOR_SOURCE_ROOT`**

```bash
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
OUT="$STATE/$EXAMPLE/$DEVICE"
python -m tools.fashion_record --example "$EXAMPLE" --backend jittor --device "$DEVICE" --output "$OUT/jittor"
python -m tools.fashion_parity --reference "$OUT/torch" --repeat "$OUT/torch-repeat" \
    --candidate "$OUT/jittor" --output "$OUT/comparison.json"
```

录制时调用 Ray 原训练函数，固定初始权重和输入，种子为 2026。每轮每个进程训练一个批次，共更新三次。L2 比较首步输出、损失、输入梯度和参数梯度。L3 还检查三步参数更新和相邻步骤的连续性。原生两次结果须完全一致。Jittor 逐元素误差上限为 `1e-6 + 1e-5 × |参考值|`。查看 `comparison.json` 的 `l2`、`l3` 和 `errors`。检查失败返回非零退出码。范围限于这三步，不涵盖收敛、性能或断点恢复。

<a id="detection"></a>

## Ray Data 离线目标检测

[运行示例](../examples/ray_data_detection.py)读取固定版 Ray 笔记本的预处理和推理单元。使用 4 张合成图片、随机权重、64 像素缩放和每批 2 张图片，检查返回的图片、标签数量及检测框形状。空检测结果是允许的。这个流程不评估检测精度。

先激活上文的 Jittor 环境，设置 `VISION_SOURCE` 并保留 `JITTOR_HOME`。每个推理进程只在执行单个批次时将 torchvision 的 NMS、分组 NMS 和 RoIAlign 调用转给 Jittor，退出时恢复绑定。原生对照请另用匹配的 PyTorch 和 torchvision 环境，将 `--backend` 改为 `torch`。CUDA 需要可用的单卡环境、独立编译缓存和可见的 GPU，使用 `--device cuda`。预处理始终使用 CPU。

在自己的 Ray Data 任务中，在工作进程首次导入 torchvision 前选择源码。仅在单线程进程中用下方上下文包住推理调用。它临时修改进程内共享的模块绑定，请勿跨线程或异步任务交叠使用。正常返回或抛出异常后都会恢复原绑定。原生 PyTorch 进程直接使用配套的 torchvision。

```python
from jittor_ray.vision import detection_ops, select_vision

select_vision()


def predict(model, images):
    import torch

    with torch.no_grad(), detection_ops():
        return model(images)
```

```bash
python -m pip install 'ray[data]==2.48.0' pillow
mkdir -p "$STATE"
export VISION_SOURCE="$STATE/vision"
if [ ! -d "$VISION_SOURCE" ]; then
    git clone --no-checkout https://github.com/pytorch/vision.git "$VISION_SOURCE"
    git -C "$VISION_SOURCE" checkout 4260301135e34180d865426765487113f84e7707
fi
test "$(git -C "$VISION_SOURCE" rev-parse HEAD)" = 4260301135e34180d865426765487113f84e7707 || exit 1
curl -fL https://raw.githubusercontent.com/ray-project/ray/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/examples/batch_inference_object_detection.ipynb -o "$STATE/detection.ipynb"
python examples/ray_data_detection.py --backend jittor --device cpu --notebook "$STATE/detection.ipynb"
```

## RLlib 的 Torch 激活层配置

[RLlib 示例配置](rllib-config.md)

Ray 2.48 的部分模型需要一个可无参构造的激活层。当 `relu` 解析到需要输入张量的函数时，可在创建模块前显式选择层名。在已安装 RLlib 的环境中，从仓库根目录运行以下代码。

```python
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from jittor_ray.rllib import torch_model_config

settings = DefaultModelConfig(fcnet_activation="relu")
spec = RLModuleSpec(model_config=torch_model_config(settings))
assert spec.model_config["fcnet_activation"] == "ReLU"
```

`torch_model_config` 接受字典或 `DefaultModelConfig` 实例，返回浅拷贝的字典。只在顶层的 `fcnet_activation`、`conv_activation`、`head_fcnet_activation`、`hidden_layer_activation`、`feature_net_activation`、`inverse_net_activation` 和 `forward_net_activation` 中将 `relu`、`elu`、`silu` 转成 `ReLU`、`ELU`、`SiLU`。保留自定义对象和原配置。验收时单独记录显式配置与默认配置。

<a id="lightning"></a>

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
