# Reproduce training comparisons

[中文](training.md) · [Acceptance criteria](testing.en.md) · [Tasks and results](validation.en.md)

Run from the jittor-ray checkout. Search by the official script name without `.py`. For example, use `agents_act_in_sequence` for the multi-agent example `agents_act_in_sequence.py`.

```bash
python -m tools.training list agents_act_in_sequence
python -m tools.training list
```

Each row lists the example, device, precision, recorder, training worker count and Jittor commit. Use the same device type and precision for all three runs. For RLlib, the worker count refers to the local learner. Evaluation workers run separately. The validation table retains the Accelerate save failure and FP16 gradient mismatch. These two paths have no replay command here.

Each comparison observes a fixed training slice. Depending on the example, it runs one trial, uses a small local dataset or replays one learner batch. For an ordinary training run use the [example launcher](quickstart.en.md) instead. To adapt a model configuration, use [RLlib configuration](rllib-config.en.md). Your own application does not need to import the recording tools.

## Environment

Follow the [setup guide](quickstart.en.md) to create separate Python environments and the [upstream guide](upstream-guide.en.md#arguments) to prepare `RAY_ROOT`. Use the same Ray 2.48.0 sources and installed package in both. Add the jittor-ray checkout to `PYTHONPATH` for Ray workers. Keep the Ray source checkout off that path.

The native reference uses `torch==2.11.0+cu128`, including CPU runs. Use `torchvision==0.26.0+cu128` for native vision runs. Point `JITTOR_SOURCE_ROOT` at a clean checkout of the listed revision with matching compat installed. Use separate environments and compilation caches for each revision and device. For vision tasks, configure [VISION_SOURCE](quickstart.en.md#fashion).

| Path | Additional dependencies and inputs |
|---|---|
| RLlib | Prepare `ray[rllib]==2.48.0` in both environments. Depending on the example, add `pygame==2.6.1`, `pettingzoo==1.24.3`, `pymunk==6.9.0`, `ale-py==0.10.2`, `opencv-python-headless==4.10.0.84` or `open-spiel==1.5`. Set `SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy` on headless hosts. MAML imports `matplotlib==3.9.4` even when plotting is disabled. |
| FashionMNIST | Prepare [the same dataset](quickstart.en.md#fashion) in both environments. |
| `mnist_pytorch` | Pass `--data` to each recorder with the directory containing the original MNIST training files `train-images-idx3-ubyte.gz` and `train-labels-idx1-ubyte.gz`. |
| `transformers_torch_trainer_basic` | `transformers==4.46.3`, `datasets==3.1.0`, `accelerate==1.1.1`, `safetensors==0.4.5`. Uses a small local vocabulary, fixed samples and a single BERT layer. |
| Lightning | Install `pytorch-lightning==2.2.5` for TensorBoard training and `1.9.5` for `mnist_ptl_mini` in separate environments with `torchmetrics==0.11.4` and `tensorboard==2.19.0`. The tuning trial generates images offline. |

On CUDA, keep only the allocated devices visible and use the NCCL configuration from the [quickstart](quickstart.en.md#fashion) for multi-worker training. The value of `--data` must be the same absolute dataset path in both terminals. Run and compare only recordings from the same checkout. Keep each output directory private because Ray checkpoint and episode files can contain serialized Python objects.

## Record and compare

Use two terminals on the same host. Set these variables in both. Choose a new output directory outside the checkout for each full set of runs. For CUDA, allocate the listed devices first. The fractional GPU example needs one visible GPU.

```bash
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$PWD"
export OUT="$STATE/parity-sample"
export CASE=agents_act_in_sequence DEVICE=cpu DTYPE=float32
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
```

Run the two reference recordings from the native PyTorch terminal with the Jittor shim disabled.

```bash
for role in torch torch-repeat; do
  python -m tools.training "$role" "$CASE" "$DEVICE" --dtype "$DTYPE" \
    --ray-source "$RAY_ROOT" --output "$OUT" || break
done
```

After both succeed, run the candidate in the Jittor terminal.

```bash
python -m tools.training jittor "$CASE" "$DEVICE" --dtype "$DTYPE" \
  --ray-source "$RAY_ROOT" --output "$OUT"
```

Compare from the native terminal.

```bash
python -m tools.training compare "$CASE" "$DEVICE" --dtype "$DTYPE" --output "$OUT"
```

Read `comparison.json` in `$OUT/$CASE/$DEVICE/$DTYPE/`. Some workflows save the native repeat comparison separately as `repeat.json`. On a nonzero exit, check the three recordings and native repeat before investigating the first mismatch. L2 compares values before the first update. L3 also checks three consecutive updates and the restoration scope in the validation table.

The RLlib PPO and VPG probes collect native experience and replay fixed inputs and initial weights. Fresh rollouts can yield different trajectories. For FP64, first record the native FP32 run under the same output root. Set `DTYPE=float64` and repeat the three recordings and comparison. RLlib reuses only the inputs and initial weights from the native FP32 fixture. The ModelV2 migration uses a CPU reference with oneDNN disabled. Digests in the table identify the original runs. Replays leave the table unchanged.

When the table shows several rollouts for a configuration, the command uses the seeded reset. Links on earlier rows lead to this current configuration. Freshly collected inputs can differ from historical samples. Keep the `torch` directory for the entire comparison. Curiosity examples also reuse the native episodes to check the reward computation before training.
