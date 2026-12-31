# Official tutorials

[中文](upstream-guide.md)

Use the tutorials and commands from the pinned upstream revision:

- [Ray 2.48.0](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd)
- [Examples](https://github.com/ray-project/ray/tree/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples)
- [Task index](support.en.md)

Prepare the model, datasets and distributed services required by each tutorial. The support page groups examples by concrete workflow: independent features stay separate, while model and launch variants share a task. Flat layouts link a real representative file. Priority runs from everyday core workflows through extensions and scaling to specialized scenarios. The offline integration example is [examples/offline_training.py](../examples/offline_training.py).

## Look up an example command

The [argument index](../examples/arguments.csv) lists selected example paths and device-specific arguments. An empty argument field uses the script defaults. From this repository, point `--ray-root` at the pinned Ray source checkout. The tool checks the file digest against the recorded source and prints a Bash command without executing it.

```bash
python tools/example_command.py --ray-root "$RAY_ROOT" --device cpu python/ray/tune/examples/tune_basic_example.py
```

Use `--device` to select arguments. Prepare the runtime, visible devices, data and optional packages separately. Run the printed command from a working directory suitable for the example. Check the `setup` column first. `serve` denotes local Ray Serve on 127.0.0.1 port 8000, `external` denotes an external framework, and `cupy-2gpu` needs CuPy with two GPUs. The index does not establish support for a new runtime or verify device execution.
