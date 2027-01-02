# Ray on Jittor

[中文](README.md)

Ray 2.48.0 integration, official tests and reproducible CPU examples for the Jittor Torch frontend.

The offline example saves and restores a three-step model through Ray Train TorchCheckpoint, comparing gradients and parameters. Official tests cover AIR tensors, DataFrame conversion and checkpoints.

## Find a Ray example

Use the [setup guide](docs/quickstart.en.md) to install the package and activate the Torch frontend. Look up a Ray filename or a task name from any directory. The lookup does not start Ray.

```bash
jittor-ray find action_masking_rl_module.py --en
jittor-ray find streaming_tutorial.py --device cuda --en
jittor-ray doctor --runtime
```

For [scripts with recorded arguments](docs/upstream-guide.en.md#arguments), set `RAY_ROOT` to the pinned Ray checkout and add `--ray-root "$RAY_ROOT"` to `find`. The installed package checks the script digest and prints the launch command. Paths under `examples/` refer to runnable workflows in the jittor-ray checkout. Reusable integrations are in [jittor_ray/](jittor_ray/).

The [support table](docs/support.en.md) links each documented task to its instructions through **Run**. Device links open the measured configuration. Some entries require a different Jittor revision, a local dataset or explicit model settings. See [RLlib configuration](docs/rllib-config.en.md) for the opt-in activation resolver.

## Validation progress

[L1 validation records](docs/validation.en.md) list each official example by device. The cumulative totals combine the [historical baseline](docs/l1-baseline.en.md) and retests, counting each task once. A retest counts toward the last column only when both frameworks pass the same configuration on all selected devices in one revision. Device columns count passes independently.

<!-- l1-coverage:start -->

| Scope | Environment | CPU | CUDA | All selected devices |
|---|---|---:|---:|---:|
| Cumulative | Jittor | 109/129 | 54/63 | 115/142 |
| Cumulative | Native PyTorch | 113/129 | 57/63 | 120/142 |
| Baseline | Jittor | 93/129 | 42/63 | 97/142 |
| Baseline | Native PyTorch | 113/129 | 57/63 | 120/142 |

Excluding 11 external framework environment checks, cumulative passes are Jittor 104/131 · Native PyTorch 109/131.

<!-- l1-coverage:end -->

Cumulative results include explicit model configurations and offline inference. The [support matrix](docs/support.en.md) identifies the subset retested on the pinned build. [Official unit tests](docs/validation.en.md#unit-tests) and the [three-step training comparison](docs/validation.en.md#offline-training) are evaluated separately. To compare a particular official example, follow the [training replay guide](docs/training.en.md).

[Previous CPU run on `0a23c241`](https://github.com/JittorEcosystem/jittor-ray/actions/runs/51608236613) · Both backends passed 11/11 official tests. The three-step comparison matched across all 60 scalar observations.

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
| Jittor / jittor-compat | `2.0.0` / [`92efde5bfc62`](https://github.com/Jittor/jittor/tree/92efde5bfc62848c13f9512ad85567c223f8bb7d) |
| Native reference | PyTorch `2.11.0+cpu` |
| Python | 3.11 |

This is a testing and integration repository. Public Torch API fixes belong in jittor-compat; computation fixes belong in Jittor. Library-specific runtime patches are added only after a reproducible private-API incompatibility.

[Maintenance](docs/development.en.md) · [Source and license](docs/sources.en.md)
