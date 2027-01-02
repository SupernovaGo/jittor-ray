# Tests and acceptance

[中文](testing.md)

Run the original official tests in each environment:

```bash
python tools/run_upstream_tests.py --backend jittor --output "$STATE/official-jittor.json"
python tools/run_upstream_tests.py --backend torch --output "$STATE/official-torch.json"
```

`--node` selects a locked official node and may be repeated. Default nodes are listed below. Official configuration and conftest files are retained; installed runtime module hashes must match the upstream pin.

- `python/ray/air/tests/test_torch_tensor_utils.py::test_move_tensors_to_device`
- `python/ray/air/tests/test_torch_tensor_utils.py::test_move_invalid_batch_type`
- `python/ray/train/tests/test_torch_checkpoint.py::test_from_state_dict`
- `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_invalid_args`
- `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_single_tensor`
- `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_single_tensor_dtype`
- `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_single_tensor_columns`
- `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_multi_input`
- `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_multi_input_single_dtype`
- `python/ray/train/tests/test_torch_utils.py::TestConvertPandasToTorch::test_multi_input_multi_dtype`
- `python/ray/train/tests/test_torch_utils.py::test_contains_tensor`

Ray wheels omit the official `ray.tests` fixture package; the runner exposes its unchanged snapshot while importing the runtime from the installed wheel.

<a id="acceptance-criteria"></a>

## Acceptance criteria

| Level | Evidence |
|---|---|
| L1 | Selected official API completes; setup/call/teardown all pass. |
| L2 | Independent native reference, identical weights/inputs/dtype/device; outputs, all parameter/input gradients; declared atol/rtol. |
| L3 | Three-step loss, parameter and gradient trajectories; checkpoint restoration where applicable. |
| L4 | Representative sizes, synchronized timing, memory and declared performance targets. |

Select a runnable representative configuration per task, recording model/checkpoint, size, dtype, physical device, tolerances and target level. Other variants remain unverified. CPU, CUDA, ROCm and Ascend are validated separately. Record actual tensor placement and zero fallback for tested nodes and workers.

The local example uses a Linear model, fixed weight 0.25 and bias 0.1, SGD lr=0.05, three steps, batch=4, width=2, float32; atol=1e-6 and rtol=1e-5. Ray Train runs TorchCheckpoint save/restore. All outputs, gradients and updated parameters are materialized and checked on CPU.

Unverified: matching execution evidence is missing. Partially verified: listed configurations have passed. Blocked: a recorded prerequisite or failure remains. Skips and expected failures are recorded separately.

[Current results](validation.en.md)

The nightly CPU workflow reruns the 11 selected official nodes and the three-step numerical example. The default runner selection matches this regression scope.

## Ray worker device check

Use separate Jittor and native PyTorch environments. Run the CUDA checks inside a job with one GPU allocated. Omit `--device` to check CPU placement.

For CUDA, start a fresh job shell with a working CUDA build and keep the scheduler’s GPU assignment. The quickstart exports CPU-only settings that hide GPUs and disable NVCC. Set `JITTOR_SOURCE_ROOT` to the clean pinned checkout in the Jittor environment.

```bash
python tools/run_ray_worker.py --backend jittor --device cuda --output "$STATE/worker-jittor.json"
python tools/run_ray_worker.py --backend torch --device cuda --output "$STATE/worker-torch.json"
```

The script starts a local Ray node and runs a float32 forward and backward pass in a separate worker process. The JSON records the Ray GPU assignment, visible device, interpreter, framework import path, tensor placement, loss and gradient. The Jittor check also requires zero backend fallbacks. This check covers Ray worker placement and basic computation. Official tests, `TorchTrainer` and multi-device communication have separate acceptance criteria.

## RLlib activation resolver

Install the integration package and Ray RLlib 2.48.0. In an isolated Jittor CPU environment, run each check in a fresh process. With the switch off, the check temporarily installs the resolver and restores the original. With the switch on, the driver and a Ray worker check the three layer constructors. In a separate native CPU environment without the shim, repeat the second command with `--backend torch`. The native resolver must remain unchanged.

```bash
CUDA_VISIBLE_DEVICES="" JITTOR_RAY_RLLIB_ACTIVATIONS=0 python tools/check_rllib_activation.py --backend jittor
CUDA_VISIBLE_DEVICES="" JITTOR_RAY_RLLIB_ACTIVATIONS=1 python tools/check_rllib_activation.py --backend jittor
```

<a id="training-comparisons"></a>

## Training comparisons for official examples

For RLlib, a fresh rollout may change the learner input even with fixed framework seeds. Rows marked **seeded reset** set the local environment seed to 2026 on its first reset. Rows marked **fresh rollout** keep the initial reset unseeded. Both use the same recorded batch and starting parameters across backends within a comparison. FP64 replays use the corresponding native FP32 inputs. The tolerance and optimizer parameters stay fixed. A pass on one batch does not establish agreement on other rollouts.

[Validation](validation.en.md) lists selected configurations by device. L2 and L3 use Ray 2.48.0, Jittor (default `92efde5b`, Lightning tuning and ModelV2 migration on `c4d276d9`) and an independent PyTorch 2.11.0+cu128 environment. Each comparison runs a native reference, a native repeat and Jittor in separate processes on the same device with seed 2026. Checks cover starting weights, inputs, shapes, dtypes, tensor placement and zero Jittor fallbacks per process. The native repeats have zero maximum absolute error at all three steps.

- L2 covers outputs, loss, all trainable parameter gradients and differentiable input gradients before the first update. Integer tokens are checked by value along with embedding parameter gradients.
- L3 also checks three consecutive losses, gradients, updated parameters and step continuity. Restore coverage is explicit. Restoring weights alone leaves optimizer state untested. The pinned Accelerate run stopped during full-model serialization. Its numerical results are retained and the workflow remains blocked.
- Except for the dedicated FP16 comparison, each element must satisfy `|candidate − reference| ≤ 1e-6 + 1e-5 × |reference|`. The three numbers give maximum absolute errors over fields and ranks at steps 1 through 3. Decisions use elementwise reports. A first-step mismatch confined to updated parameters preserves L2 and fails L3. FP64 reruns appear alongside the original FP32 outcomes.

Lightning tuning uses layer widths 32 and 64 and a learning rate of 0.001. Training runs the first three steps with the official Lightning model, data module and optimizer on the L1 synthetic data. Search and validation callbacks are outside this comparison. The custom logger checks output for a fixed return and actual policy loss. The multi-policy reporter checks policy mappings and column labels.

Standard RLlib training replays native experience and weights in a local Learner. Checks cover policy outputs, action log probabilities, losses, gradients and PPO values, separately for each trainable policy. Standard PPO replays three times within one iteration. VPG and configurations marked “three iterations” update once per iteration. Coverage is limited to selected training batches and excludes complete environment sampling sequences, convergence and performance.

The `training.records` section of the [ledger](../support/results.json) stores SHA-256 digests of the official source, measurement code, three runs and comparison reports. Validation displays the first 12 characters of the first report digest. Run `python tools/support_matrix.py` to check records and generated pages. Raw tensors and logs remain outside Git.

Use [training comparisons](training.en.md) to select the device, precision and recorder for an official task. The Run links in the support table launch examples. Use the comparison links to record fixed inputs and check numerical errors.

One grid point was used for checkpoint selection. Three measured iterations and checkpoints were reported to Tune and the model weights were restored from step 2. The custom experiment restored weights twice and checked phase and evaluation fields. The first update after restoration retained the previous optimizer learning rate on both backends. A fractional GPU trial used one local learner inside a Ray task assigned 0.5 GPU on one visible RTX 4090. Evaluation compares logits on fixed observations and checks the evaluator weights against the expected training version. Curiosity checks cover forward and inverse losses, intrinsic rewards and updates to both modules on fixed transitions.

In the FP64 checkpoint selection and custom experiment replays, Ray converts weights through FP32 on restore. Even native PyTorch could not recover bitwise FP64 values. Restored tensors must match the same conversion exactly and meet the original tolerance against saved values. ModelV2 migration also ran with oneDNN disabled in native PyTorch on the original FP32 inputs, recurrent states and initial parameters. The default reference update mismatch remains visible.

Parallel evaluation targets four episodes per iteration across two workers. CUDA runs produced four to nine, varying even across native repeats. The comparison covers training batches, fixed-observation logits and evaluator weight versions. Asynchronous episode counts and returns are outside numerical parity.

The transfer test starts from shared native pretrained weights and checks two-policy updates. OpenSpiel covers main policy updates against a fixed random opponent. The recovery test injects one fault at environment step three and checks sub-environment restart and subsequent policy updates. The centralized critic uses two fixed samples and checks opponent input gradients. Both value losses exceed the clipping limit of 10 at step three, making critic gradients zero. The separate local value branch remains unused. MAML checks inner adaptation and outer updates.

Offline CQL uses the official policy and loss with 256 synthetic transitions per step and shared normal and uniform random inputs. Checks cover the policy, twin Q networks, entropy coefficient and target network. Behavior cloning and PPO use the official models and learners for three updates each. Each peak combines corresponding steps from both stages. The fixed batch of 64 synthetic samples excludes full offline datasets and return thresholds. The training comparison uses `92efde5b`. The L1 return thresholds were verified separately on `c4d276d9`. The FP32 cloning update mismatch carried over to the initial PPO weights. The FP64 replay reuses the initial weights and checks the PPO starting point after restoration through FP32.

APPO passes 63 rewards through the example callbacks, shared actor and connector, consumes them once and adds one bootstrap step. The comparison covers three local learner updates with a fixed target network. It excludes asynchronous scheduling and long-term target synchronization.

The FP16 example uses the official loss scale of 1000 and Adam epsilon of 1e-4 with `atol=1e-3` and `rtol=1e-2`. The native repeat was identical. The entropy metric had different dtypes. A separate check of the saved arrays found mismatched scaled gradients at step 1 and updated weights at step 2. The three peaks include scaled quantities.
