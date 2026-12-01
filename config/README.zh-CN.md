[English](README.md) | [简体中文](README.zh-CN.md)

# 实验配置

发布配置包含英文参数说明。

- `muse.yaml`：完整MUSE流程的独立顶层入口配置（与 `appworld/qwen35_9b/muse.yaml` 完全一致）。
- `appworld/qwen35_9b/`：顶层包含 `muse.yaml`、`base_model.yaml` 与 `vanilla_grpo.yaml`，并按研究问题拆分为 `components/`（RQ2）、`supervision/`（RQ3，含 `oracle25_*.yaml` 及补充 `supplementary_oracle10/`）与 `gating/`（RQ4 `always_on.yaml` 与 `random_gating.yaml`）。
- `appworld/qwen35_27b/`：固定权重符号对比配置，包含 `base_model.yaml`、`experience.yaml`、`toolset.yaml`、`experience_principle.yaml` 与 `muse_symbolic.yaml`。

9B发布配置默认将推理端设为TP=2、显存利用率0.65、并发数64，27B配置设为TP=4、利用率0.8与并发数32。

主实验最多运行八轮进化，从90个任务的APPWorld训练集抽取oracle任务，并在全部168个 `test_normal` 任务上评估。名义25% oracle条件固定以随机种子24选取22个任务。与论文结果对照时，请保持任务划分与评估范围一致。

通过 `MUSE_MODEL_ROOT` 与 `MUSE_OUTPUT_ROOT` 指定本地存储路径，配置加载器会自动解析 `${MUSE_REPO_ROOT}`，实验跟踪器凭据同样通过环境变量注入。可选的 `experience`、`general_principles` 与 `functional_toolset` 配置段通过 `type`（默认 `base`）选择实现，省略对应配置段、设为 `null` 或 `enabled: false` 均可跳过该组件。若显式开启了某条 `engine` 进化开关，则对应组件配置段必须存在且启用。可选的 `model_weight_trainer` 配置段承载 `type: base` 及权重更新专属的 `algorithm`/`replay` 参数，`training` 保留通用采样与共享VERL worker设置，运行时选项仍位于 `training` 与 `model_runtime`，缺省 `model_weight_trainer` 时兼容读取旧的 `training.type`。内存共享推理依托 `SharedModelRuntimeState` 运行，无需构造权重训练器、奖励计算器或回放缓冲区，但仍需保留worker后端以及actor、优化器和硬件相关配置。

## 原型扩展

新建扩展配置支持通过 `extends`（按YAML相对路径解析）继承已有配置，映射字段按递归方式合并，列表与标量直接覆盖，详见[扩展指南](../docs/extending.zh-CN.md)。

- `bfcl/evaluation.yaml`：BFCL多轮环境评估。
- `multi_hop_reasoning/evaluation.yaml`：带托管检索的Multi-Hop Reasoning评估。
- `examples/single_pass.yaml`：已注册的自定义进化recipe。
