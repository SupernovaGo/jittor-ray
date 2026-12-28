# L1 示例对照表

[中文](l1-baseline.md) · [English](l1-baseline.en.md)

**Jittor L1 跨版本累计通过 111/142 项**，其中复测新增 14 项。扣除外部框架环境检查后为 100/131。复测要求在同一版本、同一配置下，两个框架均通过全部所选设备。包含离线推理和显式模型配置。

| 复测新增通过任务 | Jittor 版本 |
|---|---|
| [PyTorch 分布式训练入门](validation.md#task-5bd94c415348) | `92efde5b`, `2f78cfaa` |
| [分布式图像分类训练](validation.md#task-2c4f93f7e272) | `92efde5b`, `2f78cfaa` |
| [Transformers 分布式训练](validation.md#task-985bb70c8b7a) | `92efde5b`, `2f78cfaa` |
| [生成结果流式服务](validation.md#task-acf30101121c) | `92efde5b`, `90c501d0` |
| [目标检测批量推理](validation.md#task-714564f3dc09) | `92efde5b`, `2f78cfaa` |
| [文本分类服务](validation.md#task-1a331d320704) | `92efde5b`, `90c501d0` |
| [TensorBoard 训练监控](validation.md#task-f3a70e69fddc) | `92efde5b`, `5683a577` |
| [策略动作掩码](validation.md#task-1a8692e0bc24) | `92efde5b`, `2f78cfaa` |
| [自定义观测预处理](validation.md#task-4acc5348affb) | `92efde5b`, `90c501d0` |
| [观测帧堆叠](validation.md#task-dc308a3b7848) | `92efde5b`, `2f78cfaa` |
| [观测均值方差归一化](validation.md#task-3841760fff69) | `92efde5b`, `2f78cfaa` |
| [历史动作与奖励连接](validation.md#task-b736c79bfa12) | `92efde5b`, `90c501d0` |
| [离线强化学习](validation.md#task-e4f17d8f4722) | `92efde5b`, `2f78cfaa` |
| [内在好奇心模型探索](validation.md#task-c511febc74e3) | `92efde5b`, `2f78cfaa` |

## 历史基线

Jittor 97/142 · PyTorch 120/142

总数包含 11 项标有 † 的外部框架任务。单独扣除这些任务后，结果为 Jittor 86/131 · PyTorch 109/131。

Ray `03491225d59a1ffde99c3628969ccf456be13efd` · Jittor `e05f8d44e83587449fd4287a0c171065f17fdcab`

实测版本包含 DDP 设备分配、NCCL 超时和序列化修复，源码与[上游合并提交 `307663f9`](https://github.com/Jittor/jittor/commit/307663f936ac0fbaad7082e2b486276901fd4a87) 一致。[支持表](support.md)单独标明仓库锁定版结果。

Git tree · `9b5f2c68c2b82559bc308d1e902fbe1c68bc2e2c`

每个任务按环境分别计数，代表配置在所有选定设备上均通过才计 1 项。横线表示未选该设备。缺少硬件的任务保留在分母中。部分示例缩小了数据规模或更换依赖后复测。本表仅记录执行结果，数值一致性、性能及其余变体另行验收。

Torch 模型导出单独计分，TensorFlow 入口的结果不计入该项。Lightning 调参示例在原生环境配合 Lightning 1.9.5 通过，换用 2.2.5 后两端均失败。

| 环境 | CPU | CUDA | 所选设备均通过 |
|---|---:|---:|---:|
| PyTorch | 113/129 | 57/63 | 120/142 |
| Jittor | 93/129 | 42/63 | 97/142 |

## 分模块结果

| 模块 | 任务数 | Jittor 通过 | PyTorch 通过 | 仅 PyTorch 通过 | 两端均未完整通过 |
|---|---:|---:|---:|---:|---:|
| Train | 17 | 5 | 13 | 8 | 4 |
| Tune | 21 | 17 | 19 | 2 | 2 |
| Data | 5 | 4 | 5 | 1 | 0 |
| Serve | 32 | 25 | 27 | 2 | 5 |
| RLlib | 63 | 43 | 53 | 10 | 10 |
| AIR | 1 | 1 | 1 | 0 | 0 |
| Util | 3 | 2 | 2 | 0 | 1 |

最后一列含 Serve 的两项专用硬件检查。两端结果不同的任务仍需逐项定位原因。

## 仅 PyTorch 完整通过的任务 (23)

| 任务与证据 | Jittor 未通过的设备及结果 |
|---|---|
| [PyTorch 分布式训练入门](validation.md#task-5bd94c415348) | CPU · 失败 / CUDA · 失败 |
| [分布式图像分类训练](validation.md#task-2c4f93f7e272) | CPU · 失败 / CUDA · 失败 |
| [Transformers 分布式训练](validation.md#task-985bb70c8b7a) | CPU · 失败 / CUDA · 失败 |
| [生成结果流式服务](validation.md#task-acf30101121c) | CUDA · 失败 |
| [目标检测批量推理](validation.md#task-714564f3dc09) | CPU · 失败 / CUDA · 失败 |
| [文本分类服务](validation.md#task-1a331d320704) | CUDA · 失败 |
| [Ax 实验搜索](validation.md#task-a924e3d86df8) | CPU · 失败 |
| [DeepSpeed 分布式训练](validation.md#task-745ebfae204a) | CUDA · 前置阻塞 |
| [TensorBoard 训练监控](validation.md#task-f3a70e69fddc) | CPU · 失败 |
| [策略动作掩码](validation.md#task-1a8692e0bc24) | CPU · 失败 / CUDA · 失败 |
| [策略模块新接口迁移](validation.md#task-42257cdb709f) | CPU · 失败 |
| [自定义观测预处理](validation.md#task-4acc5348affb) | CPU · 失败 / CUDA · 失败 |
| [观测帧堆叠](validation.md#task-dc308a3b7848) | CPU · 失败 / CUDA · 失败 |
| [观测均值方差归一化](validation.md#task-3841760fff69) | CPU · 失败 / CUDA · 失败 |
| [历史动作与奖励连接](validation.md#task-b736c79bfa12) | CPU · 失败 / CUDA · 失败 |
| [确定性采样与训练调试](validation.md#task-626eb7bffacd) | CPU · 失败 |
| [离线强化学习](validation.md#task-e4f17d8f4722) | CPU · 失败 |
| [行为克隆与 PPO 微调](validation.md#task-70417023bb7c) | CPU · 失败 |
| [图神经网络分布式训练](validation.md#task-0788cd878e68) | CPU · 失败 |
| [Lightning 模型调参](validation.md#task-ebf3b19687c6) | CPU · 失败 |
| [Horovod 分布式训练](validation.md#task-d610dc6e5fd9) | CPU · 前置阻塞 / CUDA · 前置阻塞 |
| [Horovod 训练调参](validation.md#task-0cb51454076f) | CPU · 前置阻塞 / CUDA · 前置阻塞 |
| [内在好奇心模型探索](validation.md#task-c511febc74e3) | CPU · 失败 / CUDA · 失败 |

## 逐项结果

† 表示报告明确标记为外部框架。这些任务仅证明对应环境能运行该路径。[作业号、源文件和原始产物哈希](../support/l1_baseline.csv)

| 任务 | PyTorch CPU | Jittor CPU | PyTorch CUDA | Jittor CUDA |
|---|---|---|---|---|
| [PyTorch 分布式训练入门](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/torch_quick_start.py) | 通过 | 失败 | 通过 | 失败 |
| [分布式图像分类训练](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/torch_fashion_mnist_example.py) | 通过 | 失败 | 通过 | 失败 |
| [超参数搜索入门](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/tune_basic_example.py) | 通过 | 通过 | — | — |
| [PyTorch 模型调参](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/mnist_pytorch.py) | 通过 | 通过 | 通过 | 通过 |
| [分布式训练与 Tune 集成](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/tune_torch_regression_example.py) | 通过 | 通过 | 通过 | 通过 |
| [Transformers 分布式训练](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/transformers/transformers_torch_trainer_basic.py) | 通过 | 失败 | 通过 | 失败 |
| [Ray Data 数据集与批处理入门](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/doc_code/key_concepts.py) | 通过 | 通过 | — | — |
| [数据预处理与特征变换](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/doc_code/preprocessors.py) | 通过 | 通过 | — | — |
| [Serve 部署入门](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/quickstart.py) | 通过 | 通过 | — | — |
| [Transformers 生成与翻译服务](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/translator_example.py) | 通过 | 通过 | 通过 | 通过 |
| [Whisper 语音识别服务](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/whisper_example.py) † | — | — | 通过 | 通过 |
| [服务动态批处理](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/batching_guide.py) | 通过 | 通过 | — | — |
| [生成结果流式服务](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/streaming_tutorial.py) | 通过 | 通过 | 通过 | 失败 |
| [图像分类批量推理](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/examples/huggingface_vit_batch_prediction.ipynb) | 通过 | 通过 | 通过 | 通过 |
| [目标检测批量推理](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/examples/batch_inference_object_detection.ipynb) | 通过 | 失败 | 通过 | 失败 |
| [vLLM 文本生成服务](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/vllm_example.py) | — | — | 前置阻塞 | 前置阻塞 |
| [文本分类服务](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/distilbert.py) | 通过 | 通过 | 通过 | 失败 |
| [图像分类服务](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/image_classifier_example.py) | 通过 | 通过 | 通过 | 通过 |
| [目标检测服务](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/object_detection.py) | — | — | 前置阻塞 | 前置阻塞 |
| [图像生成服务](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/stable_diffusion.py) | — | — | 失败 | 失败 |
| [训练后策略推理](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/inference/policy_inference_after_training.py) | 通过 | 通过 | — | — |
| [ASHA 异步早停调参](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/async_hyperband_example.py) | 通过 | 通过 | — | — |
| [HyperBand 资源调度](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/hyperband_example.py) | 通过 | 通过 | — | — |
| [Optuna 超参数搜索](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/optuna_example.py) | 通过 | 通过 | — | — |
| [HyperOpt 条件搜索空间](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/hyperopt_conditional_search_space_example.py) | 通过 | 通过 | — | — |
| [贝叶斯优化搜索](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/bayesopt_example.py) | 通过 | 通过 | — | — |
| [Ax 实验搜索](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/ax_example.py) | 通过 | 失败 | — | — |
| [BOHB 调参](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/bohb_example.py) | 通过 | 通过 | — | — |
| [Nevergrad 无梯度搜索](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/nevergrad_example.py) | 通过 | 通过 | — | — |
| [PBT 群体训练调参](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pbt_example.py) | 通过 | 通过 | — | — |
| [PB2 群体贝叶斯调参](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pb2_example.py) | 通过 | 通过 | — | — |
| [调参检查点保存与恢复](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/custom_func_checkpointing.py) | 通过 | 通过 | — | — |
| [调参日志记录](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/logging_example.py) | 通过 | 通过 | — | — |
| [MLflow 实验跟踪](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/mlflow_example.py) | 通过 | 通过 | — | — |
| [Accelerate 分布式训练](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/accelerate/accelerate_torch_trainer.py) | 通过 | 通过 | 通过 | 通过 |
| [DeepSpeed 分布式训练](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/deepspeed/deepspeed_torch_trainer.py) | — | — | 通过 | 前置阻塞 |
| [自定义数据源](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/data/doc_code/custom_datasource_example.py) | 通过 | 通过 | — | — |
| [WandB 训练实验跟踪](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/lightning_exp_tracking_wandb.py) | 前置阻塞 | 前置阻塞 | — | — |
| [TensorBoard 训练监控](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/lightning_exp_tracking_tensorboard.py) | 通过 | 失败 | — | — |
| [Comet 训练实验跟踪](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/experiment_tracking/lightning_exp_tracking_comet.py) | 前置阻塞 | 前置阻塞 | — | — |
| [自定义分布式 Trainer](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/air/examples/custom_trainer.py) | 通过 | 通过 | — | — |
| [多模型复用服务](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/multiplexed.py) | 通过 | 通过 | — | — |
| [FastAPI 服务接入](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/fastapi_example.py) | 通过 | 通过 | — | — |
| [Gradio 交互服务](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/gradio-integration.py) | 通过 | 通过 | — | — |
| [HTTP 请求与连接管理](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/http_guide/http_guide.py) | 通过 | 通过 | — | — |
| [HTTP 流式响应](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/http_guide/streaming_example.py) | 通过 | 通过 | — | — |
| [WebSocket 双向服务](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/http_guide/websockets_example.py) | 通过 | 通过 | — | — |
| [gRPC 服务接入](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/grpc_proxy/grpc_guide.py) | 通过 | 通过 | — | — |
| [多模型服务组合](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/model_composition/chaining_example.py) | 通过 | 通过 | — | — |
| [参数化服务应用构建](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/app_builder.py) | 通过 | 通过 | — | — |
| [服务部署配置与更新](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/configure_serve_deployment/model_deployment.py) | 通过 | 通过 | — | — |
| [模型服务自动扩缩容](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/autoscale_model_comp_example.py) | 通过 | 通过 | — | — |
| [自定义请求路由](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/custom_request_router_app.py) | 通过 | 通过 | — | — |
| [服务过载保护](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/load_shedding.py) | 通过 | 通过 | — | — |
| [请求并发与超时管理](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/requests_best_practices.py) | 通过 | 通过 | — | — |
| [服务故障恢复](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/fault_tolerance/sleepy_pid.py) | 通过 | 通过 | — | — |
| [服务日志与指标监控](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/monitoring/custom_metric_snippet.py) | 通过 | 通过 | — | — |
| [部署依赖隔离](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/varying_deps.py) | 通过 | 通过 | — | — |
| [文本分类生产部署](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/production_guide/text_ml.py) | 通过 | 通过 | 通过 | 通过 |
| [Ray Client 远程调参](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/util/client/examples/run_tune.py) | 失败 | 失败 | — | — |
| [强化学习训练指标采集](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/metrics/custom_metrics_in_algorithm_training_step.py) | 通过 | 通过 | 通过 | 通过 |
| [策略检查点保存与恢复](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/checkpoints/checkpoint_by_custom_criteria.py) | 通过 | 通过 | — | — |
| [策略模型导出](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/checkpoints/onnx_torch_lstm.py) | 失败 | 失败 | — | — |
| [自定义 Gym 环境](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/custom_gym_env.py) | 通过 | 通过 | 通过 | 通过 |
| [环境渲染与录像](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/env_rendering_and_recording.py) | 通过 | 通过 | 通过 | 通过 |
| [异步环境向量化](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/async_gym_env_vectorization.py) | 通过 | 通过 | 通过 | 通过 |
| [多智能体环境动作调度](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/agents_act_in_sequence.py) | 通过 | 通过 | 通过 | 通过 |
| [Protobuf 观测空间](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/env_w_protobuf_observations.py) | 通过 | 通过 | 通过 | 通过 |
| [外部环境 TCP 接入](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/env_connecting_to_rllib_w_tcp_client.py) | 证据不足 | 证据不足 | 证据不足 | 证据不足 |
| [Unity3D 仿真接入](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/unity3d_env_local.py) | 前置阻塞 | 前置阻塞 | — | — |
| [多臂老虎机推荐环境](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/envs/classes/multi_agent/bandit_envs_recommender_system.py) | 通过 | 通过 | — | — |
| [自定义策略网络](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/custom_lstm_rl_module.py) | 通过 | 通过 | 通过 | 通过 |
| [策略动作掩码](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/action_masking_rl_module.py) | 通过 | 失败 | 通过 | 失败 |
| [策略模块新接口迁移](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/migrate_modelv2_to_new_api_stack_by_config.py) | 通过 | 失败 | — | — |
| [策略预训练与多智能体迁移](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/rl_modules/pretraining_single_agent_training_multi_agent.py) | 通过 | 通过 | — | — |
| [自定义观测预处理](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/single_agent_observation_preprocessor.py) | 通过 | 失败 | 通过 | 失败 |
| [字典观测展平](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/flatten_observations_dict_space.py) | 通过 | 通过 | 通过 | 通过 |
| [观测帧堆叠](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/frame_stacking.py) | 通过 | 失败 | 通过 | 失败 |
| [观测均值方差归一化](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/mean_std_filtering.py) | 通过 | 失败 | 通过 | 失败 |
| [历史动作与奖励连接](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/connectors/prev_actions_prev_rewards.py) | 通过 | 失败 | 通过 | 失败 |
| [自定义策略评估](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/evaluation/custom_evaluation.py) | 通过 | 通过 | 通过 | 通过 |
| [训练并行策略评估](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/evaluation/evaluation_parallel_to_training.py) | 通过 | 通过 | 通过 | 通过 |
| [确定性采样与训练调试](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/debugging/deterministic_sampling_and_training.py) | 通过 | 失败 | 通过 | 通过 |
| [PPO 策略模块加载](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/ppo_load_rl_modules.py) | 失败 | 失败 | — | — |
| [PPO 自定义损失](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/ppo_with_custom_loss_fn.py) | 通过 | 通过 | 通过 | 通过 |
| [PPO 学习率调度](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/ppo_with_torch_lr_schedulers.py) | 通过 | 通过 | 通过 | 通过 |
| [价值函数独立优化器](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/learners/separate_vf_lr_and_optimizer.py) | 通过 | 通过 | 通过 | 通过 |
| [自回归动作建模](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/actions/autoregressive_actions.py) | 通过 | 通过 | 通过 | 通过 |
| [自定义动作分布](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/actions/custom_action_distribution.py) | 通过 | 通过 | 通过 | 通过 |
| [嵌套动作空间](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/actions/nested_action_spaces.py) | 通过 | 通过 | 通过 | 通过 |
| [多智能体协同训练](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/multi_agent_cartpole.py) | 通过 | 通过 | 通过 | 通过 |
| [启发式与学习策略混合](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/custom_heuristic_policy.py) | 通过 | 通过 | 通过 | 通过 |
| [PettingZoo 独立策略训练](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/pettingzoo_independent_learning.py) | 通过 | 通过 | 通过 | 通过 |
| [PettingZoo 参数共享训练](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/pettingzoo_parameter_sharing.py) | 通过 | 通过 | 通过 | 通过 |
| [OpenSpiel 自博弈](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/multi_agent/self_play_with_open_spiel.py) | 通过 | 通过 | 通过 | 通过 |
| [集中式 Critic 训练](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/centralized_critic.py) | 通过 | 通过 | — | — |
| [经验回放缓冲区](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/replay_buffer_api.py) | 失败 | 失败 | — | — |
| [离线经验数据采集](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/cartpole_recording.py) | 通过 | 通过 | — | — |
| [自定义离线训练输入](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/custom_input_api.py) | 失败 | 失败 | — | — |
| [离线强化学习](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/offline_rl.py) | 通过 | 失败 | — | — |
| [行为克隆与 PPO 微调](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/offline_rl/train_w_bc_finetune_w_ppo.py) | 通过 | 失败 | — | — |
| [强化学习实验定制](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_tune/custom_experiment.py) | 通过 | 通过 | — | — |
| [强化学习日志定制](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_tune/custom_logger.py) | 通过 | 通过 | — | — |
| [强化学习进度监控](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_tune/custom_progress_reporter.py) | 通过 | 通过 | — | — |
| [策略混合精度训练与推理](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/gpus/float16_training_and_inference.py) | — | — | 通过 | 通过 |
| [学习器 GPU 资源分配](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/gpus/fractional_gpus_per_learner.py) | — | — | 通过 | 通过 |
| [环境采样器 GPU 分配](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/gpus/gpus_on_env_runners.py) | — | — | 通过 | 通过 |
| [环境故障恢复](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/fault_tolerance/crashing_and_stalling_env.py) | 通过 | 通过 | 通过 | 通过 |
| [NCCL AllReduce 集合通信](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/util/collective/examples/nccl_allreduce_example.py) † | — | — | 通过 | 通过 |
| [NCCL 点对点通信](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/util/collective/examples/nccl_p2p_example_multigpu.py) † | — | — | 通过 | 通过 |
| [强化学习策略服务](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/ray_serve/ray_serve_with_rllib.py) | 通过 | 通过 | — | — |
| [图神经网络分布式训练](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch_geometric/distributed_sage_example.py) | 通过 | 失败 | — | — |
| [Transformer PBT 调参](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pbt_transformers/pbt_transformers.py) | 失败 | 失败 | — | — |
| [DCGAN PBT 调参](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/pbt_dcgan_mnist/pbt_dcgan_mnist_func.py) | 失败 | 失败 | — | — |
| [Lightning 模型调参](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/mnist_ptl_mini.py) | 通过 | 失败 | — | — |
| [LightGBM 模型调参](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/lightgbm_example.py) † | 通过 | 通过 | — | — |
| [XGBoost 模型调参与资源调整](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/xgboost_example.py) † | 通过 | 通过 | — | — |
| [TensorFlow 分布式训练入门](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tensorflow_quick_start.py) † | 通过 | 通过 | — | — |
| [TensorFlow 图像分类训练](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tensorflow_mnist_example.py) † | 通过 | 通过 | — | — |
| [TensorFlow 自编码器训练](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tensorflow_autoencoder_example.py) | 失败 | 失败 | — | — |
| [TensorFlow 分布式训练调参](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/tf/tune_tensorflow_mnist_example.py) † | 通过 | 通过 | — | — |
| [TensorFlow 与 Keras 模型调参](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/tune/examples/tf_mnist_example.py) † | 通过 | 通过 | — | — |
| [Horovod 分布式训练](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/horovod/horovod_pytorch_example.py) | 通过 | 前置阻塞 | 通过 | 前置阻塞 |
| [Horovod 训练调参](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/horovod/horovod_tune_example.py) | 通过 | 前置阻塞 | 通过 | 前置阻塞 |
| [AWS Neuron 模型服务](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/aws_neuron_core_inference_serve.py) (缺硬件) | — | — | — | — |
| [自定义 VPG 算法](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/algorithms/vpg_custom_algorithm.py) | 通过 | 通过 | 通过 | 通过 |
| [共享数据 Actor 的 APPO 算法](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/algorithms/appo_custom_algorithm_w_shared_data_actor.py) | 通过 | 通过 | 通过 | 通过 |
| [MAML 元学习](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/algorithms/maml_lr_supervised_learning.py) | 通过 | 通过 | — | — |
| [计数式探索奖励](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curiosity/count_based_curiosity.py) | 通过 | 通过 | 通过 | 通过 |
| [距离式探索奖励](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curiosity/euclidian_distance_based_curiosity.py) | 通过 | 通过 | 通过 | 通过 |
| [内在好奇心模型探索](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curiosity/intrinsic_curiosity_model_based_curiosity.py) | 通过 | 失败 | 通过 | 失败 |
| [课程学习](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/curriculum/curriculum_learning.py) | 通过 | 通过 | 通过 | 通过 |
| [分层强化学习](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/hierarchical/hierarchical_training.py) | 通过 | 通过 | 通过 | 通过 |
| [无人机航点控制](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/quadx_waypoints.py) | 失败 | 失败 | 失败 | 失败 |
| [训练数据预取与传输测速](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/python/ray/train/examples/pytorch/torch_data_prefetch_benchmark/auto_pipeline_for_host_to_device_data_transfer.py) | — | — | 失败 | 失败 |
| [Intel Gaudi 模型服务](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/intel_gaudi_inference_serve.py) (缺硬件) | — | — | — | — |
| [Scikit-learn 模型服务](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/sklearn_quickstart.py) † | 通过 | 通过 | — | — |
| [TensorFlow 模型服务](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/doc/source/serve/doc_code/tutorial_tensorflow.py) † | 通过 | 通过 | — | — |
| [旧版参数化动作空间](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/parametric_actions_cartpole.py) | 失败 | 失败 | — | — |
| [旧版注意力策略训练](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/attention_net_supervised.py) | 失败 | 失败 | — | — |
| [旧版策略连接器推理](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/connectors/run_connector_policy.py) | 通过 | 通过 | — | — |
| [旧版检查点自博弈](https://github.com/ray-project/ray/blob/03491225d59a1ffde99c3628969ccf456be13efd/rllib/examples/_old_api_stack/connectors/self_play_with_policy_checkpoint.py) | 失败 | 失败 | — | — |
