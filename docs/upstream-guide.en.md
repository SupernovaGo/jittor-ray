# Official tutorials

[中文](upstream-guide.md)

[Offline training and tuning](offline-train.en.md)

[Run individual Ray workflows](workflows.en.md)

Use the tutorials and commands from the pinned upstream revision:

- [Ray 2.48.0](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd)
- [Examples](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples)
- [Task index](support.en.md)

Prepare the model, datasets and distributed services required by each tutorial. The support page groups examples by concrete workflow: independent features stay separate, while model and launch variants share a task. Flat layouts link a real representative file. Priority runs from everyday core workflows through extensions and scaling to specialized scenarios. The offline integration example is [examples/offline_training.py](../examples/offline_training.py).

<a id="arguments"></a>

## Look up an example command

If you already have a full Ray checkout at the pinned commit, export its absolute path as `RAY_ROOT`. Otherwise run the following once in Bash. This creates a separate source directory for examples. Continue importing Ray from the installed wheel. Keep the source checkout off `PYTHONPATH`.

```bash
export STATE="${STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/jittor-ray}"
mkdir -p "$STATE"
export RAY_ROOT="$(mktemp -d "$STATE/ray.XXXXXX")"
git init "$RAY_ROOT"
git -C "$RAY_ROOT" remote add origin https://github.com/ray-project/ray.git
git -C "$RAY_ROOT" fetch --depth 1 origin 03491225d59a1ffde99c3628969ccf456be13efd
git -C "$RAY_ROOT" checkout --detach FETCH_HEAD
```

The [argument index](../examples/arguments.csv) lists selected example paths and device-specific arguments. An empty argument field uses the script defaults. From this repository, point `--ray-root` at the pinned Ray source checkout. The tool checks the file digest against the recorded source and prints a Bash command without executing it.

```bash
python tools/example_command.py --ray-root "$RAY_ROOT" --device cpu python/ray/tune/examples/tune_basic_example.py
```

With the installed package, you can also verify the same files and print the final command outside the jittor-ray checkout. This works for entries in the argument table. A modified script fails the digest check. Run the printed command only after preparing its dependencies. The validation link points to the recorded versions and devices.

```bash
jittor-ray find tune_basic_example.py --device cpu --ray-root "$RAY_ROOT" --en
```

Use `--device` to select arguments. Prepare the runtime, visible devices, data and optional packages separately. Run the printed command from a working directory suitable for the example. Check the `setup` column first. `serve` denotes local Ray Serve on 127.0.0.1 port 8000, `external` denotes an external framework, and `cupy-2gpu` needs CuPy with two GPUs. The index does not establish support for a new runtime or verify device execution.

For the CPU Ax search and RLlib module migration examples, use Jittor `c4d276d954fcfa76fbaa3e608c10d6eb65566e64` in a separate environment with its own shim and cache. Ax uses `ax-platform==0.3.2` and `botorch==0.8.5` for ten smoke trials. For migration, install `ray[rllib]==2.48.0` and retain the default return threshold of 350.
