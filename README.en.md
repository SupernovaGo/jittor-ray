# Ray on Jittor

[中文](README.md)

Ray 2.48.0 integration, official tests and reproducible CPU examples for the Jittor Torch frontend.

The offline example saves and restores a three-step model through Ray Train TorchCheckpoint, comparing gradients and parameters. Official tests cover AIR tensors, DataFrame conversion and checkpoints.

## Validation progress

**Jittor L1 · 111/142 tasks passed across revisions**, including 14 additional tasks from [retests](docs/support.en.md). Excluding 11 external framework checks, the count is 100/131. Each retest requires both backends to pass the same configuration on all selected devices at one revision. This includes explicit activation settings and offline detection without an accuracy check.

### Historical baseline

The [L1 results for 142 official examples](docs/l1-baseline.en.md) cover Train, Tune, Data, Serve, RLlib, AIR and Util. A task counts once and must pass on every selected device.

| Environment | CPU | CUDA | Distinct tasks |
|---|---:|---:|---:|
| Jittor | 93/129 | 42/63 | 97/142 |
| Native PyTorch | 113/129 | 57/63 | 120/142 |

Both environments passed 97 tasks. Only PyTorch passed another 23. Neither completed the remaining 22, including two that required unavailable hardware. Excluding 11 external framework environment checks gives 86/131 for Jittor and 109/131 for PyTorch.

The example runs used the same source tree as upstream `307663f9`. A separate [official test run](docs/validation.en.md#unit-retest) on `f722430a` passed all 11 CPU tests under Jittor. CUDA had 20 passes, two skips and one transfer timing failure. The [three-step CPU comparison](docs/validation.en.md#offline-training) reached L3 on that revision. The [support matrix](docs/support.en.md) distinguishes the pinned build.

[Pinned CPU run](https://github.com/JittorEcosystem/jittor-ray/actions/runs/51608236613) · Both backends passed 11/11 official tests. The three-step comparison matched across all 60 scalar observations.

## What is included

- Pinned official source, tests and licenses
- Independent Jittor/PyTorch execution and numerical comparison
- Task-level support and per-device validation records
- Offline training, checkpoint and timing tools

## Get started

1. [Install and run](docs/quickstart.en.md)
2. [Official tutorials](docs/upstream-guide.en.md)
3. [Tests and numerical acceptance](docs/testing.en.md)
4. [Benchmarks](docs/benchmarks.en.md)

[Function and device support](docs/support.en.md) · [Validation records](docs/validation.en.md)

## Versions and ownership

| Component | Version |
|---|---|
| Ray | `2.48.0` / [`03491225d59a`](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd) |
| Jittor / jittor-compat | `2.0.2` / [`0a23c2410cf3`](https://github.com/Jittor/jittor/tree/0a23c2410cf3571e15200466b4caf4019f90d8cf) |
| Native reference | PyTorch `2.11.0+cpu` |
| Python | 3.11 |

This is a testing and integration repository. Public Torch API fixes belong in jittor-compat; computation fixes belong in Jittor. Library-specific runtime patches are added only after a reproducible private-API incompatibility.

[Maintenance](docs/development.en.md) · [Source and license](docs/sources.en.md)
