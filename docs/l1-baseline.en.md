# L1 example baseline

[中文](l1-baseline.md) · [English](l1-baseline.en.md)

**Jittor L1 · 111/142 tasks passed across revisions** (14 additional tasks from retests). Excluding external framework checks, the count is 100/131. Each retest requires both backends to pass the same configuration on all selected devices at one revision. This includes offline inference and explicit model settings.

| Additional passes | Jittor revisions |
|---|---|
| [Distributed PyTorch training basics](validation.en.md#task-5bd94c415348) | `92efde5b`, `2f78cfaa` |
| [Distributed image classification training](validation.en.md#task-2c4f93f7e272) | `92efde5b`, `2f78cfaa` |
| [Distributed Transformers training](validation.en.md#task-985bb70c8b7a) | `92efde5b`, `2f78cfaa` |
| [Streaming generation serving](validation.en.md#task-acf30101121c) | `92efde5b`, `90c501d0` |
| [Batch object detection](validation.en.md#task-714564f3dc09) | `92efde5b`, `2f78cfaa` |
| [Text-classification serving](validation.en.md#task-1a331d320704) | `92efde5b`, `90c501d0` |
| [TensorBoard training monitoring](validation.en.md#task-f3a70e69fddc) | `92efde5b`, `5683a577` |
| [Policy action masking](validation.en.md#task-1a8692e0bc24) | `92efde5b`, `2f78cfaa` |
| [Custom observation preprocessing](validation.en.md#task-4acc5348affb) | `92efde5b`, `90c501d0` |
| [Observation frame stacking](validation.en.md#task-dc308a3b7848) | `92efde5b`, `2f78cfaa` |
| [Observation normalization](validation.en.md#task-3841760fff69) | `92efde5b`, `2f78cfaa` |
| [Previous actions and rewards](validation.en.md#task-b736c79bfa12) | `92efde5b`, `90c501d0` |
| [Offline reinforcement learning](validation.en.md#task-e4f17d8f4722) | `92efde5b`, `2f78cfaa` |
| [Intrinsic curiosity model exploration](validation.en.md#task-c511febc74e3) | `92efde5b`, `2f78cfaa` |

## Historical baseline

Jittor 97/142 · PyTorch 120/142

The totals include 11 tasks marked † for external frameworks. Excluding these tasks, the counts are Jittor 86/131 · PyTorch 109/131.

Ray `03491225d59a1ffde99c3628969ccf456be13efd` · Jittor `e05f8d44e83587449fd4287a0c171065f17fdcab`

The tested build includes the DDP placement, NCCL timeout and serialization fixes. It matches the source tree of [upstream merge `307663f9`](https://github.com/Jittor/jittor/commit/307663f936ac0fbaad7082e2b486276901fd4a87). The [support matrix](support.en.md) keeps pinned results separate.

Git tree · `9b5f2c68c2b82559bc308d1e902fbe1c68bc2e2c`

A task counts once when its representative configuration passed on every selected device in that environment. A dash means unselected. Missing hardware stays in the denominator. Runs include reduced workloads and retries with different dependencies. They do not establish numerical parity, speed or coverage of every variant.

For Torch model export, the separate TensorFlow entry is excluded. The Lightning tuning example passed in the PyTorch environment with Lightning 1.9.5. The 2.2.5 retry failed in both environments.

| Environment | CPU | CUDA | All selected devices |
|---|---:|---:|---:|
| PyTorch | 113/129 | 57/63 | 120/142 |
| Jittor | 93/129 | 42/63 | 97/142 |

## Results by component

| Component | Tasks | Jittor passes | PyTorch passes | PyTorch only | Neither completed |
|---|---:|---:|---:|---:|---:|
| Train | 17 | 5 | 13 | 8 | 4 |
| Tune | 21 | 17 | 19 | 2 | 2 |
| Data | 5 | 4 | 5 | 1 | 0 |
| Serve | 32 | 25 | 27 | 2 | 5 |
| RLlib | 63 | 43 | 53 | 10 | 10 |
| AIR | 1 | 1 | 1 | 0 | 0 |
| Util | 3 | 2 | 2 | 0 | 1 |

The two Serve hardware checks count in the last column. A gap alone does not identify which project needs a fix.

## Tasks passed only by PyTorch (23)

| Task and evidence | Jittor outcome by affected device |
|---|---|
| [Distributed PyTorch training basics](validation.en.md#task-5bd94c415348) | CPU · Fail / CUDA · Fail |
| [Distributed image classification training](validation.en.md#task-2c4f93f7e272) | CPU · Fail / CUDA · Fail |
| [Distributed Transformers training](validation.en.md#task-985bb70c8b7a) | CPU · Fail / CUDA · Fail |
| [Streaming generation serving](validation.en.md#task-acf30101121c) | CUDA · Fail |
| [Batch object detection](validation.en.md#task-714564f3dc09) | CPU · Fail / CUDA · Fail |
| [Text-classification serving](validation.en.md#task-1a331d320704) | CUDA · Fail |
| [Ax search](validation.en.md#task-a924e3d86df8) | CPU · Fail |
| [Distributed training with DeepSpeed](validation.en.md#task-745ebfae204a) | CUDA · Blocked |
| [TensorBoard training monitoring](validation.en.md#task-f3a70e69fddc) | CPU · Fail |
| [Policy action masking](validation.en.md#task-1a8692e0bc24) | CPU · Fail / CUDA · Fail |
| [Policy module API migration](validation.en.md#task-42257cdb709f) | CPU · Fail |
| [Custom observation preprocessing](validation.en.md#task-4acc5348affb) | CPU · Fail / CUDA · Fail |
| [Observation frame stacking](validation.en.md#task-dc308a3b7848) | CPU · Fail / CUDA · Fail |
| [Observation normalization](validation.en.md#task-3841760fff69) | CPU · Fail / CUDA · Fail |
| [Previous actions and rewards](validation.en.md#task-b736c79bfa12) | CPU · Fail / CUDA · Fail |
| [Deterministic sampling and debugging](validation.en.md#task-626eb7bffacd) | CPU · Fail |
| [Offline reinforcement learning](validation.en.md#task-e4f17d8f4722) | CPU · Fail |
| [Behavior cloning and PPO fine-tuning](validation.en.md#task-70417023bb7c) | CPU · Fail |
| [Distributed graph neural network training](validation.en.md#task-0788cd878e68) | CPU · Fail |
| [Lightning model tuning](validation.en.md#task-ebf3b19687c6) | CPU · Fail |
| [Horovod distributed training](validation.en.md#task-d610dc6e5fd9) | CPU · Blocked / CUDA · Blocked |
| [Horovod tuning](validation.en.md#task-0cb51454076f) | CPU · Blocked / CUDA · Blocked |
| [Intrinsic curiosity model exploration](validation.en.md#task-c511febc74e3) | CPU · Fail / CUDA · Fail |

## Task results

† The report flags an external framework. A pass covers the environment only. [Jobs, sources and artifact digests](../support/l1_baseline.csv)

| Task | PyTorch CPU | Jittor CPU | PyTorch CUDA | Jittor CUDA |
|---|---|---|---|---|
| [Distributed PyTorch training basics](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/torch_quick_start.py) | Pass | Fail | Pass | Fail |
| [Distributed image classification training](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/torch_fashion_mnist_example.py) | Pass | Fail | Pass | Fail |
| [Hyperparameter tuning basics](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/tune_basic_example.py) | Pass | Pass | — | — |
| [PyTorch model tuning](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/mnist_pytorch.py) | Pass | Pass | Pass | Pass |
| [Distributed training with Tune](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/tune_torch_regression_example.py) | Pass | Pass | Pass | Pass |
| [Distributed Transformers training](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/transformers/transformers_torch_trainer_basic.py) | Pass | Fail | Pass | Fail |
| [Ray Data datasets and batch processing](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/doc_code/key_concepts.py) | Pass | Pass | — | — |
| [Data preprocessing and feature transforms](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/doc_code/preprocessors.py) | Pass | Pass | — | — |
| [Serve deployment basics](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/quickstart.py) | Pass | Pass | — | — |
| [Transformers generation and translation serving](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/translator_example.py) | Pass | Pass | Pass | Pass |
| [Whisper speech-recognition serving](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/whisper_example.py) † | — | — | Pass | Pass |
| [Dynamic request batching](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/batching_guide.py) | Pass | Pass | — | — |
| [Streaming generation serving](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/streaming_tutorial.py) | Pass | Pass | Pass | Fail |
| [Batch image classification](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/examples/huggingface_vit_batch_prediction.ipynb) | Pass | Pass | Pass | Pass |
| [Batch object detection](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/examples/batch_inference_object_detection.ipynb) | Pass | Fail | Pass | Fail |
| [vLLM text-generation serving](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/vllm_example.py) | — | — | Blocked | Blocked |
| [Text-classification serving](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/distilbert.py) | Pass | Pass | Pass | Fail |
| [Image-classification serving](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/image_classifier_example.py) | Pass | Pass | Pass | Pass |
| [Object-detection serving](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/object_detection.py) | — | — | Blocked | Blocked |
| [Image-generation serving](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/stable_diffusion.py) | — | — | Fail | Fail |
| [Post-training policy inference](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/inference/policy_inference_after_training.py) | Pass | Pass | — | — |
| [ASHA tuning](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/async_hyperband_example.py) | Pass | Pass | — | — |
| [HyperBand scheduling](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/hyperband_example.py) | Pass | Pass | — | — |
| [Optuna search](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/optuna_example.py) | Pass | Pass | — | — |
| [HyperOpt conditional search](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/hyperopt_conditional_search_space_example.py) | Pass | Pass | — | — |
| [Bayesian optimization](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/bayesopt_example.py) | Pass | Pass | — | — |
| [Ax search](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/ax_example.py) | Pass | Fail | — | — |
| [BOHB tuning](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/bohb_example.py) | Pass | Pass | — | — |
| [Nevergrad search](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/nevergrad_example.py) | Pass | Pass | — | — |
| [Population-based training](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pbt_example.py) | Pass | Pass | — | — |
| [Population-based bandits](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pb2_example.py) | Pass | Pass | — | — |
| [Tuning checkpoints](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/custom_func_checkpointing.py) | Pass | Pass | — | — |
| [Tuning logging](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/logging_example.py) | Pass | Pass | — | — |
| [MLflow experiment tracking](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/mlflow_example.py) | Pass | Pass | — | — |
| [Distributed training with Accelerate](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/accelerate/accelerate_torch_trainer.py) | Pass | Pass | Pass | Pass |
| [Distributed training with DeepSpeed](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/deepspeed/deepspeed_torch_trainer.py) | — | — | Pass | Blocked |
| [Custom data sources](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/doc_code/custom_datasource_example.py) | Pass | Pass | — | — |
| [WandB experiment tracking](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/lightning_exp_tracking_wandb.py) | Blocked | Blocked | — | — |
| [TensorBoard training monitoring](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/lightning_exp_tracking_tensorboard.py) | Pass | Fail | — | — |
| [Comet experiment tracking](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/lightning_exp_tracking_comet.py) | Blocked | Blocked | — | — |
| [Custom distributed trainers](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/air/examples/custom_trainer.py) | Pass | Pass | — | — |
| [Multiplexed model serving](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/multiplexed.py) | Pass | Pass | — | — |
| [FastAPI service integration](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/fastapi_example.py) | Pass | Pass | — | — |
| [Gradio interactive serving](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/gradio-integration.py) | Pass | Pass | — | — |
| [HTTP request and connection handling](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/http_guide/http_guide.py) | Pass | Pass | — | — |
| [HTTP response streaming](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/http_guide/streaming_example.py) | Pass | Pass | — | — |
| [WebSocket serving](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/http_guide/websockets_example.py) | Pass | Pass | — | — |
| [gRPC serving](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/grpc_proxy/grpc_guide.py) | Pass | Pass | — | — |
| [Composed model services](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/model_composition/chaining_example.py) | Pass | Pass | — | — |
| [Parameterized serving applications](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/app_builder.py) | Pass | Pass | — | — |
| [Deployment configuration and updates](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/configure_serve_deployment/model_deployment.py) | Pass | Pass | — | — |
| [Model-serving autoscaling](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/autoscale_model_comp_example.py) | Pass | Pass | — | — |
| [Custom request routing](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/custom_request_router_app.py) | Pass | Pass | — | — |
| [Serving load shedding](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/load_shedding.py) | Pass | Pass | — | — |
| [Request concurrency and timeout management](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/requests_best_practices.py) | Pass | Pass | — | — |
| [Service fault recovery](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/fault_tolerance/sleepy_pid.py) | Pass | Pass | — | — |
| [Serving logs and metrics](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/monitoring/custom_metric_snippet.py) | Pass | Pass | — | — |
| [Deployment dependency isolation](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/varying_deps.py) | Pass | Pass | — | — |
| [Production text-classification deployment](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/production_guide/text_ml.py) | Pass | Pass | Pass | Pass |
| [Remote tuning with Ray Client](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/util/client/examples/run_tune.py) | Fail | Fail | — | — |
| [RL training metrics](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/metrics/custom_metrics_in_algorithm_training_step.py) | Pass | Pass | Pass | Pass |
| [Policy checkpoint saving and restoration](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/checkpoints/checkpoint_by_custom_criteria.py) | Pass | Pass | — | — |
| [Policy model export](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/checkpoints/onnx_torch_lstm.py) | Fail | Fail | — | — |
| [Custom Gym environments](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/custom_gym_env.py) | Pass | Pass | Pass | Pass |
| [Environment rendering and recording](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/env_rendering_and_recording.py) | Pass | Pass | Pass | Pass |
| [Asynchronous environment vectorization](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/async_gym_env_vectorization.py) | Pass | Pass | Pass | Pass |
| [Multi-agent environment action scheduling](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/agents_act_in_sequence.py) | Pass | Pass | Pass | Pass |
| [Protobuf observation spaces](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/env_w_protobuf_observations.py) | Pass | Pass | Pass | Pass |
| [External environment TCP integration](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/env_connecting_to_rllib_w_tcp_client.py) | Incomplete | Incomplete | Incomplete | Incomplete |
| [Unity3D simulation integration](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/unity3d_env_local.py) | Blocked | Blocked | — | — |
| [Bandit recommendation environment](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/classes/multi_agent/bandit_envs_recommender_system.py) | Pass | Pass | — | — |
| [Custom policy networks](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/custom_lstm_rl_module.py) | Pass | Pass | Pass | Pass |
| [Policy action masking](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/action_masking_rl_module.py) | Pass | Fail | Pass | Fail |
| [Policy module API migration](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/migrate_modelv2_to_new_api_stack_by_config.py) | Pass | Fail | — | — |
| [Policy pretraining and multi-agent transfer](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/pretraining_single_agent_training_multi_agent.py) | Pass | Pass | — | — |
| [Custom observation preprocessing](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/single_agent_observation_preprocessor.py) | Pass | Fail | Pass | Fail |
| [Dictionary observation flattening](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/flatten_observations_dict_space.py) | Pass | Pass | Pass | Pass |
| [Observation frame stacking](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/frame_stacking.py) | Pass | Fail | Pass | Fail |
| [Observation normalization](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/mean_std_filtering.py) | Pass | Fail | Pass | Fail |
| [Previous actions and rewards](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/prev_actions_prev_rewards.py) | Pass | Fail | Pass | Fail |
| [Custom policy evaluation](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/evaluation/custom_evaluation.py) | Pass | Pass | Pass | Pass |
| [Evaluation parallel to training](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/evaluation/evaluation_parallel_to_training.py) | Pass | Pass | Pass | Pass |
| [Deterministic sampling and debugging](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/debugging/deterministic_sampling_and_training.py) | Pass | Fail | Pass | Pass |
| [PPO module loading](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/ppo_load_rl_modules.py) | Fail | Fail | — | — |
| [Custom PPO loss](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/ppo_with_custom_loss_fn.py) | Pass | Pass | Pass | Pass |
| [PPO learning-rate scheduling](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/ppo_with_torch_lr_schedulers.py) | Pass | Pass | Pass | Pass |
| [Separate value-function optimization](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/separate_vf_lr_and_optimizer.py) | Pass | Pass | Pass | Pass |
| [Autoregressive actions](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/actions/autoregressive_actions.py) | Pass | Pass | Pass | Pass |
| [Custom action distributions](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/actions/custom_action_distribution.py) | Pass | Pass | Pass | Pass |
| [Nested action spaces](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/actions/nested_action_spaces.py) | Pass | Pass | Pass | Pass |
| [Multi-agent cooperative training](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/multi_agent_cartpole.py) | Pass | Pass | Pass | Pass |
| [Heuristic and learned policies](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/custom_heuristic_policy.py) | Pass | Pass | Pass | Pass |
| [PettingZoo independent learning](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/pettingzoo_independent_learning.py) | Pass | Pass | Pass | Pass |
| [PettingZoo parameter sharing](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/pettingzoo_parameter_sharing.py) | Pass | Pass | Pass | Pass |
| [OpenSpiel self-play](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/self_play_with_open_spiel.py) | Pass | Pass | Pass | Pass |
| [Centralized critic training](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/centralized_critic.py) | Pass | Pass | — | — |
| [Replay buffers](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/replay_buffer_api.py) | Fail | Fail | — | — |
| [Offline experience collection](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/cartpole_recording.py) | Pass | Pass | — | — |
| [Custom offline training inputs](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/custom_input_api.py) | Fail | Fail | — | — |
| [Offline reinforcement learning](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/offline_rl.py) | Pass | Fail | — | — |
| [Behavior cloning and PPO fine-tuning](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/train_w_bc_finetune_w_ppo.py) | Pass | Fail | — | — |
| [Custom RL experiments](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_tune/custom_experiment.py) | Pass | Pass | — | — |
| [Custom RL logging](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_tune/custom_logger.py) | Pass | Pass | — | — |
| [RL progress reporting](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_tune/custom_progress_reporter.py) | Pass | Pass | — | — |
| [Mixed-precision policy training and inference](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/gpus/float16_training_and_inference.py) | — | — | Pass | Pass |
| [Learner GPU allocation](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/gpus/fractional_gpus_per_learner.py) | — | — | Pass | Pass |
| [Environment-runner GPU allocation](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/gpus/gpus_on_env_runners.py) | — | — | Pass | Pass |
| [Environment fault recovery](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/fault_tolerance/crashing_and_stalling_env.py) | Pass | Pass | Pass | Pass |
| [NCCL AllReduce](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/util/collective/examples/nccl_allreduce_example.py) † | — | — | Pass | Pass |
| [NCCL point-to-point communication](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/util/collective/examples/nccl_p2p_example_multigpu.py) † | — | — | Pass | Pass |
| [RL policy serving](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_serve/ray_serve_with_rllib.py) | Pass | Pass | — | — |
| [Distributed graph neural network training](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch_geometric/distributed_sage_example.py) | Pass | Fail | — | — |
| [Transformer population-based training](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pbt_transformers/pbt_transformers.py) | Fail | Fail | — | — |
| [DCGAN population-based training](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pbt_dcgan_mnist/pbt_dcgan_mnist_func.py) | Fail | Fail | — | — |
| [Lightning model tuning](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/mnist_ptl_mini.py) | Pass | Fail | — | — |
| [LightGBM tuning](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/lightgbm_example.py) † | Pass | Pass | — | — |
| [XGBoost tuning and resource adaptation](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/xgboost_example.py) † | Pass | Pass | — | — |
| [Distributed TensorFlow training basics](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tensorflow_quick_start.py) † | Pass | Pass | — | — |
| [TensorFlow image classification](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tensorflow_mnist_example.py) † | Pass | Pass | — | — |
| [TensorFlow autoencoder training](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tensorflow_autoencoder_example.py) | Fail | Fail | — | — |
| [Distributed TensorFlow tuning](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tune_tensorflow_mnist_example.py) † | Pass | Pass | — | — |
| [TensorFlow and Keras tuning](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/tf_mnist_example.py) † | Pass | Pass | — | — |
| [Horovod distributed training](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/horovod/horovod_pytorch_example.py) | Pass | Blocked | Pass | Blocked |
| [Horovod tuning](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/horovod/horovod_tune_example.py) | Pass | Blocked | Pass | Blocked |
| [AWS Neuron serving](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/aws_neuron_core_inference_serve.py) (No hardware) | — | — | — | — |
| [Custom VPG algorithm](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/algorithms/vpg_custom_algorithm.py) | Pass | Pass | Pass | Pass |
| [APPO with shared-data actors](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/algorithms/appo_custom_algorithm_w_shared_data_actor.py) | Pass | Pass | Pass | Pass |
| [MAML meta-learning](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/algorithms/maml_lr_supervised_learning.py) | Pass | Pass | — | — |
| [Count-based curiosity](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curiosity/count_based_curiosity.py) | Pass | Pass | Pass | Pass |
| [Distance-based curiosity](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curiosity/euclidian_distance_based_curiosity.py) | Pass | Pass | Pass | Pass |
| [Intrinsic curiosity model exploration](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curiosity/intrinsic_curiosity_model_based_curiosity.py) | Pass | Fail | Pass | Fail |
| [Curriculum learning](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curriculum/curriculum_learning.py) | Pass | Pass | Pass | Pass |
| [Hierarchical reinforcement learning](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/hierarchical/hierarchical_training.py) | Pass | Pass | Pass | Pass |
| [Drone waypoint control](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/quadx_waypoints.py) | Fail | Fail | Fail | Fail |
| [Training data prefetch and transfer benchmark](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/torch_data_prefetch_benchmark/auto_pipeline_for_host_to_device_data_transfer.py) | — | — | Fail | Fail |
| [Intel Gaudi serving](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/intel_gaudi_inference_serve.py) (No hardware) | — | — | — | — |
| [Scikit-learn model serving](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/sklearn_quickstart.py) † | Pass | Pass | — | — |
| [TensorFlow model serving](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/tutorial_tensorflow.py) † | Pass | Pass | — | — |
| [Legacy parametric actions](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/parametric_actions_cartpole.py) | Fail | Fail | — | — |
| [Legacy attention policy training](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/attention_net_supervised.py) | Fail | Fail | — | — |
| [Legacy connector policy inference](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/connectors/run_connector_policy.py) | Pass | Pass | — | — |
| [Legacy checkpoint self-play](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/connectors/self_play_with_policy_checkpoint.py) | Fail | Fail | — | — |
