# Ray on Jittor

[English](README.en.md)

Ray 2.48.0 的 Jittor Torch 前端集成、官方测试与可复现 CPU 示例。

离线示例通过 Ray Train TorchCheckpoint 保存并恢复三步训练模型，对比梯度与参数。官方测试覆盖 AIR 张量、DataFrame 转换和 checkpoint。

## 查找 Ray 示例

按[安装说明](docs/quickstart.md)安装集成包并启用 Torch 前端。可以输入中文任务名或 Ray 官方文件名，查询命令不会启动 Ray。

```bash
jittor-ray find 策略动作掩码
jittor-ray find streaming_tutorial.py --device cuda
jittor-ray doctor --runtime
```

对于[参数表中的脚本](docs/upstream-guide.md#arguments)，把 `RAY_ROOT` 设为固定版本的 Ray 源码目录，给 `find` 加上 `--ray-root "$RAY_ROOT"` 即可用安装包校验脚本并打印启动命令。查询结果中的 `examples/` 指向 jittor-ray 仓库里的可运行示例。自己的项目可以直接使用 [jittor_ray/](jittor_ray/) 中的适配接口。

在[支持表](docs/support.md)中，点击任务名旁的**运行**查看用法，点击设备状态查看实测配置。部分任务需要其他 Jittor 版本、本地数据或显式模型配置。[RLlib 配置](docs/rllib-config.md)说明了可选的激活层处理方式。

## 验收进展

[官方示例的 L1 验收记录](docs/validation.md)按任务和设备列出实测结果。下表汇总[历史基线](docs/l1-baseline.md)和后续复测，每项任务只计一次。复测要求两个框架在同一版本组合、同一配置下通过全部所选设备。单个设备的通过数独立统计。

<!-- l1-coverage:start -->

| 范围 | 环境 | CPU | CUDA | 所选设备均通过 |
|---|---|---:|---:|---:|
| 跨版本累计 | Jittor | 109/129 | 54/63 | 115/142 |
| 跨版本累计 | 原生 PyTorch | 113/129 | 57/63 | 120/142 |
| 历史基线 | Jittor | 93/129 | 42/63 | 97/142 |
| 历史基线 | 原生 PyTorch | 113/129 | 57/63 | 120/142 |

扣除 11 项外部框架环境检查后，累计通过数为 Jittor 104/131 · 原生 PyTorch 109/131。

<!-- l1-coverage:end -->

累计结果包含显式模型配置和离线推理。当前锁定版本仅复测了部分示例，具体范围见[支持表](docs/support.md)。[官方单测](docs/validation.md#unit-tests)和[三步训练对照](docs/validation.md#offline-training)单独验收。需要复测具体官方示例时，按[训练对照指南](docs/training.md)选择设备和精度。

[历史版本 `0a23c241` 的 CPU 运行记录](https://github.com/JittorEcosystem/jittor-ray/actions/runs/51608236613) · 两端均通过 11/11 项官方单测，三步训练的 60 个观测值最大绝对差为 0。

## 仓库内容

- 固定上游版本、官方测试原件及许可证
- 独立 Jittor/PyTorch 执行与数值对拍
- 任务级功能支持及分芯片验证记录
- 离线训练、checkpoint 与测速工具

## 开始使用

1. [安装与运行](docs/quickstart.md)
2. [官方教程](docs/upstream-guide.md)
3. [测试与数值验收](docs/testing.md)
4. [测速](docs/benchmarks.md)

[功能与芯片支持](docs/support.md) · [验证记录](docs/validation.md)

## 版本与职责

| 组件 | 版本 |
|---|---|
| Ray | `2.48.0` / [`03491225d59a`](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd) |
| Jittor / jittor-compat | `2.0.0` / [`92efde5bfc62`](https://github.com/Jittor/jittor/tree/92efde5bfc62848c13f9512ad85567c223f8bb7d) |
| 原生参考 | PyTorch `2.11.0+cpu` |
| Python | 3.11 |

本仓库维护测试与集成。公共 Torch API 问题修回 jittor-compat，计算问题修回 Jittor；确认可复现的上游私有接口不兼容后才增加运行时适配。

[维护说明](docs/development.md) · [来源与许可证](docs/sources.md)
