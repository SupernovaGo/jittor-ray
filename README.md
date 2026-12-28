# Ray on Jittor

[English](README.en.md)

Ray 2.48.0 的 Jittor Torch 前端集成、官方测试与可复现 CPU 示例。

离线示例通过 Ray Train TorchCheckpoint 保存并恢复三步训练模型，对比梯度与参数。官方测试覆盖 AIR 张量、DataFrame 转换和 checkpoint。

## 验收进展

**Jittor L1 跨版本累计通过 111/142 项**，其中[分版本复测](docs/support.md)新增 14 项。扣除 11 项外部框架环境检查后为 100/131。复测按任务去重，要求在同一版本、同一配置下，两个框架均通过全部所选设备。包含显式激活层配置和离线目标检测流程，未验证检测精度。

本轮在锁定版本 `92efde5b` 上复测 18 个重点示例。Jittor 在 CPU 上通过 14/18，在 CUDA 上通过 12/12，原生 PyTorch 分别通过 18/18 和 12/12。上述新增的 14 项均已在这一版本跑通，其余 124 项沿用历史记录。

[CPU 单测通过 11/11，CUDA 通过 20/23](docs/validation.md#unit-tests)。双卡 6 项全部通过。两项 Arrow 用例跳过，自动搬运耗时断言失败，独立检查的 30 个输出均正确。[CPU 三步训练对照](docs/validation.md#offline-training)的 60 个观测值最大绝对差为 0。

### 历史基线

[142 项官方示例的 L1 对照表](docs/l1-baseline.md)按 Train、Tune、Data、Serve、RLlib、AIR 和 Util 汇总。每个任务在所选设备上全部跑通才计为通过。

| 环境 | CPU | CUDA | 按任务去重 |
|---|---:|---:|---:|
| Jittor | 93/129 | 42/63 | 97/142 |
| 原生 PyTorch | 113/129 | 57/63 | 120/142 |

两端均通过 97 项，仅 PyTorch 通过 23 项，另有 22 项两端均未完整通过，其中 2 项缺专用硬件。总数包含 11 项外部框架环境检查。扣除后 Jittor 通过 86/131，PyTorch 通过 109/131。

示例实测源码与上游 `307663f9` 相同。[官方单测复测](docs/validation.md#unit-retest)另用 `f722430a`，Jittor 在 CPU 上 11 项全部通过，在 CUDA 上 20 项通过、2 项跳过、1 项搬运计时失败。该版本的 [CPU 三步训练对照](docs/validation.md#offline-training)达到 L3。仓库锁定版的状态单列在[支持表](docs/support.md)中。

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
