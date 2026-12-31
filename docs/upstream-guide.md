# 官方教程

[English](upstream-guide.en.md)

使用固定上游提交的教程与命令：

- [Ray 2.48.0](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd)
- [官方示例](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples)
- [任务目录](support.md)

按教程准备模型、数据集与分布式服务。支持页按具体场景组织任务：独立功能分别列项，同场景的模型与启动变体合并；平铺脚本链接实际代表文件。任务按常用核心功能、扩展、规模化和专项场景排序。离线集成示例见 [examples/offline_training.py](../examples/offline_training.py)。

## 查询示例运行参数

[参数表](../examples/arguments.csv)列出选定的示例路径和各设备对应的参数。参数为空时沿用脚本默认值。在本仓库根目录执行以下命令，将 `--ray-root` 指向固定提交的 Ray 源码目录。工具核对原文件摘要后打印 Bash 启动命令，不会执行脚本。

```bash
python tools/example_command.py --ray-root "$RAY_ROOT" --device cpu python/ray/tune/examples/tune_basic_example.py
```

`--device` 仅选择参数。需另行准备运行环境、可见设备、数据及可选依赖，并在示例所需的工作目录中执行打印出的命令。请先查看表中 `setup` 列。标记 `serve` 的示例使用本地 Ray Serve，监听 127.0.0.1 的 8000 端口。`external` 涉及外部框架，`cupy-2gpu` 需要 CuPy 和两张 GPU。参数表不代表新环境的验收结果，也不确认实际执行设备。
