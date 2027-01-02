# 官方教程

[English](upstream-guide.en.md)

[离线训练与调参](offline-train.md)

[运行独立的 Ray 示例](workflows.md)

使用固定上游提交的教程与命令：

- [Ray 2.48.0](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd)
- [官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples)
- [任务目录](support.md)

按教程准备模型、数据集与分布式服务。支持页按具体场景组织任务：独立功能分别列项，同场景的模型与启动变体合并；平铺脚本链接实际代表文件。任务按常用核心功能、扩展、规模化和专项场景排序。离线集成示例见 [examples/offline_training.py](../examples/offline_training.py)。

<a id="arguments"></a>

## 查询示例运行参数

若已有对应提交的完整 Ray 源码，将 `RAY_ROOT` 设为其绝对路径。否则在 Bash 中执行以下命令，单独准备一份示例源码。运行时继续使用环境中安装的 Ray 包，避免把源码目录加进 `PYTHONPATH`。

```bash
export STATE="${STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/jittor-ray}"
mkdir -p "$STATE"
export RAY_ROOT="$(mktemp -d "$STATE/ray.XXXXXX")"
git init "$RAY_ROOT"
git -C "$RAY_ROOT" remote add origin https://github.com/ray-project/ray.git
git -C "$RAY_ROOT" fetch --depth 1 origin 03491225d59a1ffde99c3628969ccf456be13efd
git -C "$RAY_ROOT" checkout --detach FETCH_HEAD
```

[参数表](../examples/arguments.csv)列出选定的示例路径和各设备对应的参数。参数为空时沿用脚本默认值。在本仓库根目录执行以下命令，将 `--ray-root` 指向固定提交的 Ray 源码目录。工具核对原文件摘要后打印 Bash 启动命令，不会执行脚本。

```bash
python tools/example_command.py --ray-root "$RAY_ROOT" --device cpu python/ray/tune/examples/tune_basic_example.py
```

安装集成包后，在 jittor-ray 仓库之外也能查询参数表中的脚本。加上 `--ray-root` 后，工具校验 Ray 原文件摘要，匹配时直接打印最终启动命令。先按提示准备依赖，再执行该命令。输出中的验收链接可查看对应的实测版本和设备。

```bash
jittor-ray find tune_basic_example.py --device cpu --ray-root "$RAY_ROOT"
```

`--device` 仅选择参数。需另行准备运行环境、可见设备、数据及可选依赖，并在示例所需的工作目录中执行打印出的命令。请先查看表中 `setup` 列。标记 `serve` 的示例使用本地 Ray Serve，监听 127.0.0.1 的 8000 端口。`external` 涉及外部框架，`cupy-2gpu` 需要 CuPy 和两张 GPU。参数表不代表新环境的验收结果，也不确认实际执行设备。

CPU 上的 Ax 搜索和 RLlib 模块迁移示例使用 Jittor `c4d276d954fcfa76fbaa3e608c10d6eb65566e64`，请单独准备环境、兼容层目录和编译缓存。Ax 使用 `ax-platform==0.3.2` 和 `botorch==0.8.5` 进行 10 次短试验。模块迁移需安装 `ray[rllib]==2.48.0`，保留默认回报阈值 350。
