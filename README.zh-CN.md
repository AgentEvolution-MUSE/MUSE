[English](README.md) | [简体中文](README.zh-CN.md)

<h1 align="center">
  <img src="docs/imgs/muse_icon.png" alt="MUSE图标" width="46" align="absmiddle"> MUSE
</h1>

<h3 align="center">Metacognitive Unison Self-Evolution</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2611.38731"><img src="https://img.shields.io/badge/arXiv-2611.38731-b31b1b?logo=arxiv&logoColor=white" alt="arXiv论文"></a>
  <a href="https://huggingface.co/papers/2611.38731"><img src="https://img.shields.io/badge/Hugging_Face-Paper-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face论文"></a>
  <a href="https://agentevolution-muse.github.io/"><img src="https://img.shields.io/badge/Project-Page-green?logo=githubpages&logoColor=white" alt="项目主页"></a>
  <a href="#-引用"><img src="https://img.shields.io/badge/Citation-BibTeX-orange?logo=googlescholar&logoColor=white" alt="引用"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11+-blue" alt="Python版本"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-black" alt="许可证"></a>
  <a href="./muse/README.zh-CN.md"><img src="https://img.shields.io/badge/docs-package_guide-blue?logo=markdown" alt="文档"></a>
  <a href="https://github.com/AgentEvolution-MUSE/MUSE"><img src="https://img.shields.io/github/stars/AgentEvolution-MUSE/MUSE?style=social" alt="GitHub Stars"></a>
</p>

https://github.com/user-attachments/assets/0e35877a-8b19-41c8-a73c-3253db9b05ae

**MUSE**（Metacognitive Unison Self-Evolution，元认知协同自进化）是面向第四阶段（元认知自进化）能力构建的研究原型。系统持续监测交互历史、诊断能力短板、构造补充监督信号，并在多轮进化中协同更新模型权重、经验、通用原则与功能工具。

配套[论文](https://arxiv.org/abs/2611.38731)以六要素进化策略与五阶段进化谱系刻画智能体的自进化过程。本仓库在[APPWorld](https://github.com/StonyBrookNLP/appworld)上提供MUSE的完整实现，涵盖Qwen3.5-9B的全流程评估与Qwen3.5-27B的固定权重符号组件对比，同时开放模块化插件接口，便于开发者快速构建新的进化策略。

## 🚀 最新动态

- **[2026-12-01]** 技术报告已发布于[arXiv](https://arxiv.org/abs/2611.38731)与[Hugging Face Papers](https://huggingface.co/papers/2611.38731)：*Metacognitive Unison Self-Evolution*（arXiv:2611.38731）。
- **[2026-12-01]** 项目主页上线：[agentevolution-muse.github.io](https://agentevolution-muse.github.io/)。
- **[2026-12-01]** 开源发布MUSE完整代码库（[AgentEvolution-MUSE/MUSE](https://github.com/AgentEvolution-MUSE/MUSE)）、独立实验配置文件以及插件扩展文档。

## 📑 目录

- [🚀 最新动态](#-最新动态)
- [📑 目录](#-目录)
- [🌈 智能体进化谱系](#-智能体进化谱系)
- [🔄 自进化框架](#-自进化框架)
- [🔧 架构设计](#-架构设计)
- [🌟 基准性能](#-基准性能)
  - [RQ1：整体适应能力](#rq1整体适应能力)
  - [RQ2：组件贡献与联合适配](#rq2组件贡献与联合适配)
  - [RQ3：补充监督的有效性](#rq3补充监督的有效性)
  - [RQ4：元认知门控与进化效率](#rq4元认知门控与进化效率)
  - [RQ5：连续进化与性能稳定性](#rq5连续进化与性能稳定性)
- [🚀 快速开始](#-快速开始)
  - [第1步：环境要求](#第1步环境要求)
  - [第2步：安装依赖](#第2步安装依赖)
  - [第3步：设置环境服务](#第3步设置环境服务)
  - [第4步：配置路径并下载模型](#第4步配置路径并下载模型)
  - [第5步：开始进化](#第5步开始进化)
- [🧩 实验配置](#-实验配置)
- [🧱 基于原型进行扩展](#-基于原型进行扩展)
  - [进化策略要素到插件扩展点的映射](#进化策略要素到插件扩展点的映射)
  - [借助仓库内置Skill开发新策略](#借助仓库内置skill开发新策略)
- [🛠️ 进阶用法](#️-进阶用法)
  - [手动执行与集群执行](#手动执行与集群执行)
  - [评估与调试产物](#评估与调试产物)
- [📄 文档](#-文档)
  - [模块入口导航](#模块入口导航)
- [🔮 路线图](#-路线图)
- [📝 引用](#-引用)
- [🙏 致谢](#-致谢)
- [📜 许可证](#-许可证)
- [⭐ Star历史](#-star历史)

## 🌈 智能体进化谱系

五阶段进化谱系围绕**进化自主性**、**监督自主性**和**优化范围与协调**三个维度，逐级刻画智能体的能力演进。每个阶段均建立在前序阶段的基础能力之上：

<p align="center">
  <img src="docs/imgs/evolution_spectrum.png" alt="五阶段智能体进化谱系" width="95%">
  <br>
  <em>五阶段进化谱系中的累积能力要求。</em>
</p>

| Evolution 1.0 | Evolution 2.0 | Evolution 3.0 | **Evolution 4.0** | Evolution 5.0 |
| --- | --- | --- | --- | --- |
| 人工维护 | 交互驱动积累 | 部分自进化 | **元认知自进化** | 递归元进化 |

MUSE通过以下三项核心机制迈向第四阶段能力：

| 维度 | MUSE机制 |
| --- | --- |
| **进化自主性** | **元认知门控**决定何时触发进化，基于长期交互证据诊断能力短板，并按需选择待优化的组件。 |
| **监督自主性** | **基于交互的自监督**依托环境反馈构造补充任务与结果奖励，同时引入基于前缀势能的过程监督（Prefix-Potential Supervision），为oracle任务与合成任务提供细粒度的步骤级信号。 |
| **优化范围与协调** | **协同组件进化**统筹组件内优化与组件间同步，协同演进模型权重与各类符号资产。 |

## 🔄 自进化框架

在将智能体系统形式化为 $A = \Theta \cup \Psi \cup \Phi$（参数化认知核心 $\Theta$、显式符号资产 $\Psi$ 与运行超参数 $\Phi$）的基础上，框架将持续自进化定义为映射 $\mathcal{S}: \mathcal{A} \times \mathcal{E} \times \mathcal{H} \rightarrow \mathcal{A}$，并进一步拆解为通用的六要素进化策略：

$$
\mathcal{S}=\langle \Delta,\mathcal{C},\mathcal{M},\Gamma,\mathcal{O},\mathcal{B}\rangle
$$

该六元组独立于具体算法实现，从抽象层面刻画自进化过程的六个功能角色：

- **监督生成器** ($\Delta$)：刻画进化所需学习信号 $\delta_t = \Delta(A_t, E_t, H_t)$ 的获取或构造方式，既可来自外部oracle、教师模型或评估器，也可由智能体与环境的交互证据自主合成。
- **优化范围** ($\mathcal{C}$)：界定允许参与进化的组件空间 $\mathcal{C} \subseteq A$，刻画系统“哪些部分可以进化”，可覆盖参数结构、符号资产或运行超参数的任意子集。
- **进化优化器** ($\mathcal{M}$)：对选定组件子集执行更新 $\hat{C}_t^{\mathrm{sel}} = \mathcal{M}(A_t, C_t^{\mathrm{sel}}, \delta_t)$，刻画单轮进化内“如何更新”所选组件，涵盖信息积累、组件内优化或跨组件协同更新。
- **进化门控** ($\Gamma$)：依据当前智能体、环境与历史交互证据输出激活决策与目标子集 $\Gamma(A_t, E_t, H_t) = (\gamma_{\mathrm{act}}, C_t^{\mathrm{sel}})$，决定“何时触发进化”以及“本轮更新哪些组件”。
- **进化目标** ($\mathcal{O}$)：定义评估映射 $\mathcal{O}: \mathcal{A} \times \mathcal{E} \rightarrow \mathbb{R}$，规定衡量进化成效与指导候选选择的定量准则。
- **边界约束** ($\mathcal{B}$)：规定约束更新过程与系统行为的部署要求，例如安全性、对齐性与已有能力保持。

将优化范围 $\mathcal{C}$ 与进化门控 $\Gamma$ 显式解耦，分离了系统的架构进化能力与每轮的控制策略，使智能体既具备多组件协同进化潜力，又能在每轮按需激活目标子集。

## 🔧 架构设计

**MUSE**是上述抽象六要素框架在第四阶段（元认知自进化）上的具体实现原型：

<p align="center">
  <img src="docs/imgs/overview.png" alt="MUSE宏观架构" width="95%">
  <br>
  <em>MUSE框架的宏观架构。</em>
</p>

| 框架要素 | MUSE的具体实现 |
| --- | --- |
| **监督生成器** ($\Delta$) | 结合外部oracle监督与基于交互的自监督（从环境探索中合成补充任务并评定结果奖励），并引入Prefix-Potential过程监督，为oracle任务与合成任务共同提供步骤级学习信号。 |
| **优化范围** ($\mathcal{C}$) | 覆盖模型参数权重 ($\theta_{\mathrm{model}} \in \Theta$) 以及 $\Psi$ 中的三类显式符号资产：经验库 ($K_{\mathrm{exp}}$)、通用原则 ($P_{\mathrm{sys}}$) 与功能工具集 ($T_{\mathrm{tool}}$)。 |
| **进化优化器** ($\mathcal{M}$) | 统筹**组件内优化**（按职责更新选中的符号库或通过强化学习内化至模型权重）与**组件间同步**（将高效用经验提炼为通用原则、在检索注入阶段消解异构符号资产冲突，并在闭卷掌握验证通过后剪枝冗余辅助结构）。 |
| **进化门控** ($\Gamma$) | 通过**元认知门控**持续追踪长期部署证据、诊断能力短板，动态决定何时触发进化并将本轮更新路由至目标组件子集 $C_t^{\mathrm{sel}} \subseteq \mathcal{C}$。 |
| **进化目标** ($\mathcal{O}$) | 依据评估集上的任务成功率、平均得分与交互步数衡量候选配置，指导采纳新配置或回滚至全局最优检查点。 |
| **边界约束** ($\mathcal{B}$) | 在模型权重更新阶段通过任务级历史轨迹回放机制保障已有能力不发生退化。 |

各组件先经由专属验证机制筛选候选符号资产，再通过整体评估检验组合后的智能体表现。包级边界与扩展契约详见 **[MUSE包指南](muse/README.zh-CN.md)**。

## 🌟 基准性能

以下结果概括了[MUSE论文](https://arxiv.org/abs/2611.38731)在APPWorld上围绕五个研究问题（RQ1至RQ5）的实验发现。主要实验在全部168个 `test_normal` 任务上评估Qwen3.5-9B，最多运行八轮进化，其中 `test_normal` 作为运行环境代理，其轨迹支持元认知诊断，其分数用于跨轮次的配置选择。

**Best SR**表示观察期内的最高成功率，包含第0轮的初始智能体。**Final SR**报告观察期内最后一个候选实例的表现。**Avg. Steps**对最早达到Best SR的智能体实例在全部评估任务上的交互步数取平均。**Evo-AUC**是相对于初始智能体提升的带符号梯形积分，以八轮观察期归一化并以百分点表示。各配置名称与设置详见[实验配置](#-实验配置)与[配置清单](config/README.zh-CN.md)。

### RQ1：整体适应能力

MUSE的持续进化相比初始策略与代表性基线显著提高了任务成功率并减少了平均交互步数。从30.35% SR的Qwen3.5-9B初始策略出发，MUSE在八轮内达到54.76%的Best SR（提升24.41个百分点），同时将平均交互步数从20.66降至16.91。

| 方法 | Best SR (%) | 相比基线提升 (pp) | Avg. Steps |
| --- | ---: | ---: | ---: |
| Base Model | 30.35 | 0.00 | 20.66 |
| Reflexion | 31.55 | 1.20 | 20.80 |
| MemP | 32.74 | 2.39 | 20.60 |
| ReasoningBank | 33.33 | 2.98 | 20.60 |
| SkillMentor | 41.07 | 10.72 | 18.50 |
| Vanilla GRPO | 44.64 | 14.29 | 18.83 |
| **MUSE** | **54.76** | **24.41** | **16.91** |

本仓库提供全部MUSE变体、Vanilla GRPO及Base Model的评估配置，其余四个外部固定权重基线需运行各自的官方实现。

### RQ2：组件贡献与联合适配

在无元认知门控的oracle任务条件下，协同符号与参数更新优于单一通道适配。在固定Qwen3.5-27B权重条件下，组合符号改进将Best SR从61.91%提高至72.62%，同时将平均步数从17.97降至16.54。在9B模型上，符号与参数联合改进达到54.76%的Best SR和51.19%的Final SR，高于仅参数改进的48.21% Best SR和47.61% Final SR。

<p align="center">
  <img src="docs/imgs/rq2_symbolic_evolution.png" alt="Qwen3.5-9B与Qwen3.5-27B固定权重符号进化曲线" width="95%">
  <br>
  <em>APPWorld上固定权重的符号进化逐轮表现：Qwen3.5-9B（左）与Qwen3.5-27B（右）。</em>
</p>

| 实验设置 (Qwen3.5-9B, Oracle任务) | 符号进化 ($\Psi$) | 参数进化 ($\Theta$) | Best SR (%) | Final SR (%) | Evo-AUC | Avg. Steps |
| --- | :---: | :---: | ---: | ---: | ---: | ---: |
| Base Model | $\times$ | $\times$ | 30.35 | 30.35 | 0.00 | 20.66 |
| MUSE (Symbolic) | $\checkmark$ | $\times$ | 36.90 | 33.33 | 1.97 | 19.69 |
| Vanilla GRPO | $\times$ | $\checkmark$ | 44.64 | 44.04 | 10.83 | 18.83 |
| MUSE (Parametric) | $\times$ | $\checkmark$ | 48.21 | 47.61 | 12.91 | 17.48 |
| **MUSE (Joint)** | $\checkmark$ | $\checkmark$ | **54.76** | **51.19** | **20.28** | **15.20** |

### RQ3：补充监督的有效性

基于交互的合成任务在不同oracle规模下均提升了参数进化效果，而在联合进化中的收益取决于oracle任务供给规模。在名义25% oracle条件（90个训练任务中的22个）下，补充合成任务将MUSE (Parametric)的Best SR从45.83%提高至47.61%，将MUSE (Joint)的Best SR从45.83%提高至49.40%。在全部90个oracle任务均可用时，补充合成任务将参数进化的Best SR从48.21%提高至54.76%，而联合进化的Best SR从54.76%变为52.38%。

| 进化模式 | 任务来源 | 过程监督 (Prefix-Potential) | Best SR (%) | Final SR (%) | Evo-AUC | Avg. Steps |
| --- | --- | :---: | ---: | ---: | ---: | ---: |
| 参数进化（100% Oracle） | Oracle（Vanilla GRPO） | $\times$ | 44.64 | 44.04 | 10.83 | 18.83 |
| 参数进化（100% Oracle） | Oracle | $\checkmark$ | 48.21 | **47.61** | 12.91 | 17.48 |
| 参数进化（100% Oracle） | Oracle + Synthetic | $\checkmark$ | **54.76** | 42.26 | **14.21** | **16.70** |
| 参数进化（25% Oracle） | Oracle | $\checkmark$ | 45.83 | 39.88 | 10.94 | 19.34 |
| 参数进化（25% Oracle） | Oracle + Synthetic | $\checkmark$ | **47.61** | **47.61** | **12.17** | **17.39** |
| 联合进化（100% Oracle） | Oracle | $\checkmark$ | **54.76** | 51.19 | **20.28** | **15.20** |
| 联合进化（100% Oracle） | Oracle + Synthetic | $\checkmark$ | 52.38 | **51.78** | 16.30 | 17.52 |
| 联合进化（25% Oracle） | Oracle | $\checkmark$ | 45.83 | **45.23** | **11.72** | 18.93 |
| 联合进化（25% Oracle） | Oracle + Synthetic | $\checkmark$ | **49.40** | **45.23** | 11.57 | **18.34** |

### RQ4：元认知门控与进化效率

元认知门控在达到最高峰值成功率的同时，相比Always-on门控降低了探索轨迹开销。三种门控设置均在每一轮保留补充监督和模型更新。Exploration rollouts统计为符号与模型改进新采集的轨迹，不包含评估、历史回放、监督构建和额外验证。

<p align="center">
  <img src="docs/imgs/rq4_metacognitive_gating.png" alt="不同门控机制的探索轨迹开销与效率对比" width="95%">
  <br>
  <em>不同门控机制的逐轮探索轨迹数（左）以及任务成功率随累计探索轨迹数的变化（右）。</em>
</p>

| 门控策略 | Best SR (%) | Final SR (%) | Evo-AUC | 探索轨迹数 | 轨迹节省 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always-on | 52.38 | **51.78** | 16.30 | 31,208 | 0.00 |
| Random | 51.79 | 51.19 | **18.13** | **21,960** | **29.63** |
| **Metacognitive** | **54.76** | 46.42 | 15.96 | 22,112 | 29.15 |

元认知门控达到54.76%的Best SR，同时比Always-on门控减少29.15%的探索轨迹。在此对比中，Always-on门控取得最高的Final SR（51.78%），Random门控取得最高的Evo-AUC（18.13）。

### RQ5：连续进化与性能稳定性

多轮连续进化能够持续扩展首轮更新之外的能力提升，而长期性能保持因配置而异。在oracle任务上，MUSE (Joint)从第2轮到第8轮将SR维持在51.19%至54.76%之间，Evo-AUC达到20.28。在结合oracle与合成任务时，MUSE与MUSE (Parametric)均达到54.76%的Best SR，其中MUSE保持了更高的Final SR（46.42%，高于MUSE (Parametric)的42.26%）。MUSE在第4、5轮之后出现的性能回落表明，在持续改进过程中稳定保持峰值能力仍是后续进化策略的重要研究方向。

<p align="center">
  <img src="docs/imgs/rq5_continuous_evolution.png" alt="APPWorld上连续进化的逐轮成功率曲线" width="95%">
  <br>
  <em>APPWorld（Qwen3.5-9B）上仅使用oracle任务（左）与oracle加合成任务（右）的逐轮成功率轨迹。</em>
</p>

## 🚀 快速开始

> 如需完整的安装、配置与二次开发文档，请查阅 **[文档索引](docs/index.zh-CN.md)**、**[安装指南](docs/tutorial/install.zh-CN.md)**、**[快速开始教程](docs/tutorial/quick_start.zh-CN.md)**、**[配置指南](docs/tutorial/configuration.zh-CN.md)**、**[启动器指南](docs/launcher.zh-CN.md)** 以及 **[扩展开发指南](docs/extending.zh-CN.md)**。

### 第1步：环境要求

参考运行环境要求如下：

- Linux
- Python 3.11
- Conda
- 支持CUDA 12.8的NVIDIA GPU
- 满足张量并行训练配置的多卡GPU节点

实际显存需求取决于策略模型、上下文长度、rollout并发数及启用的组件。

### 第2步：安装依赖

克隆仓库并运行锁定依赖版本的安装脚本：

```bash
git clone https://github.com/AgentEvolution-MUSE/MUSE.git
cd MUSE
bash install.sh
conda activate qwen35
```

安装脚本配置参考CUDA、vLLM、veRL、FlashAttention和AppWorld软件栈。由于这些软件包对GPU和集群环境较为敏感，在新系统上运行前请检查 [`install.sh`](install.sh)。如需指定自定义wheel镜像源，可在运行前设置 `VLLM_WHL_URL` 环境变量。

### 第3步：设置环境服务

`install.sh` 默认已完成AppWorld环境配置，仅在跳过该步骤或需要重装时单独执行：

```bash
cd env_service/environments/appworld
bash setup.sh
cd ../../..
```

环境启动与健康状态管理由各实验YAML中的 `env` 部分控制。

### 第4步：配置路径并下载模型

```bash
export MUSE_MODEL_ROOT=/path/to/models
export MUSE_OUTPUT_ROOT=/path/to/outputs
bash download_model.sh
# For the 27B symbolic experiments:
# bash download_model.sh Qwen/Qwen3.5-27B
```

默认路径为 `<repository>/models` 和 `<repository>/outputs`。YAML路径变量由启动器和配置加载器解析。AppWorld服务从PATH中查找Conda，仅在需要显式指定激活脚本时设置 `env.conda_activate_path`。通过 `SWANLAB_API_KEY` 或 `WANDB_API_KEY` 配置跟踪器凭据，并设置你自己的跟踪器工作空间。

### 第5步：开始进化

所有实验共用同一个启动器：

```bash
python launch.py \
  --config config/muse.yaml \
  --check-config

python launch.py \
  --config config/muse.yaml
```

`--check-config` 可在启动训练前预先校验配置项与环境启动脚本路径。实际GPU运行需先备好模型权重与APPWorld数据。

后台运行命令：

```bash
mkdir -p RunningLogs
nohup python launch.py \
  --config config/muse.yaml \
  > RunningLogs/muse.log 2>&1 &
```

也可以通过 [`launch.sh`](launch.sh) 启动，该脚本会自动处理Conda激活、CUDA stubs、`FLASHINFER_JIT_DIR`、`RAY_TMPDIR`、`NCCL_*`、`TOKENIZERS_PARALLELISM` 以及自动日志命名：

```bash
# Preview resolved paths and runtime environment variables:
bash launch.sh \
  --config config/muse.yaml \
  --cuda-devices 0,1,2,3 \
  --dry-run

# Launch in background (add --foreground for interactive output):
bash launch.sh \
  --config config/muse.yaml \
  --cuda-devices 0,1,2,3
```

每次运行都会在配置的 `engine.record_dir` 下创建带时间戳的目录，发布配置将该路径设为 `${MUSE_OUTPUT_ROOT}/records`。

## 🧩 实验配置

各配置系列的组件设置详见[配置清单](config/README.zh-CN.md)。

顶层 [`config/muse.yaml`](config/muse.yaml) 直接启动完整MUSE流程。Qwen3.5-9B的论文实验配置按研究问题组织在 [`config/appworld/qwen35_9b`](config/appworld/qwen35_9b)：

| 配置文件 | 对应实验设置 |
| --- | --- |
| `muse.yaml`（`config/muse.yaml`） | 完整MUSE（元认知门控、补充监督与符号/参数联合进化） |
| `base_model.yaml` | 不进行进化的基础策略评估 |
| `vanilla_grpo.yaml` | Vanilla GRPO基线 |
| `components/experience.yaml` | 经验优化 ($K_{\mathrm{exp}}$) |
| `components/toolset.yaml` | 功能工具优化 ($T_{\mathrm{tool}}$) |
| `components/experience_principle.yaml` | 经验与通用原则优化 ($K_{\mathrm{exp}} \cup P_{\mathrm{sys}}$) |
| `components/muse_symbolic.yaml` | Oracle任务下的MUSE (Symbolic) |
| `components/muse_parametric.yaml` | Oracle任务下含Prefix-Potential过程监督的MUSE (Parametric) |
| `components/muse_joint.yaml` | Oracle任务下的MUSE (Joint) |
| `supervision/muse_parametric_synthetic.yaml` | Oracle加合成任务下的参数进化 |
| `supervision/muse_joint_synthetic.yaml` | Oracle加合成任务下的联合进化 |
| `supervision/oracle25_*.yaml` | RQ3的25%有限oracle对比配置（4份） |
| `gating/always_on.yaml` | RQ4 Always-on门控基线 |
| `gating/random_gating.yaml` | RQ4组件激活次数匹配的随机门控 |

Qwen3.5-27B固定权重符号对比配置位于 [`config/appworld/qwen35_27b`](config/appworld/qwen35_27b)，recipe扩展模板位于 [`config/examples`](config/examples)。

组件组合由 `engine.evolve_*` 标志和各子系统的启用设置控制。运行时配置部分包括：

- `env`
- `training`
- `model_weight_trainer`
- `evaluation`
- `model_runtime`
- `symbolic_embedding`
- `agent`
- `experience`
- `general_principles`
- `functional_toolset`
- `supervision_generator`
- `context_manager`
- `metacognitive_gating`
- `engine`
- `tracker`
- `rollout_runtime`

## 🧱 基于原型进行扩展

MUSE可作为开发新智能体进化策略的可复用原型，同时完整保留参考论文实现。在YAML的 `plugins` 中导入自定义插件模块，并在满足需求的最小边界上进行替换即可。

### 进化策略要素到插件扩展点的映射

| 策略要素 | 插件注册类目 | YAML配置字段 | 参考指南 |
| --- | --- | --- | --- |
| 门控与路由 ($\Gamma$) | `metacognitive_gating` | `metacognitive_gating.type` | [metacognitive_gating](muse/metacognitive_gating/README.zh-CN.md) |
| 监督生成 ($\Delta$) | `supervision_generator` | `supervision_generator.type` | [supervision_generator](muse/supervision_generator/README.zh-CN.md) |
| 符号存储 ($\mathcal{C}$) | `experience`、`principle`、`toolset` | `<section>.type` | [可选组件指南](docs/README.zh-CN.md) |
| 权重训练器 ($\mathcal{C}$) | `model_weight_trainer` | `model_weight_trainer.type` | [model_weight_trainer](muse/model_weight_trainer/README.zh-CN.md) |
| 组件更新策略 ($\mathcal{M}$) | `evolver` | `engine.evolvers.<slot>` | [evolvers](muse/evolvers/README.zh-CN.md) |
| 轮次编排策略 ($\mathcal{M}$) | `recipe` | `engine.recipe` | [recipes](muse/recipes/README.zh-CN.md)、[单次执行示例](examples/single_pass_recipe.py) |
| 交互与环境 | `agent`、`rollout_manager`、`engine` | `agent.agent_type`、`engine.rollout_manager`、`engine.engine_type` | [env_service](env_service/README.zh-CN.md)、[扩展指南](docs/extending.zh-CN.md) |

若配置中省略某符号组件段，系统不会构造对应的manager，共享推理运行时与权重优化也彼此解耦、按需初始化。工厂签名、配置默认行为与状态契约见[可选组件指南](docs/README.zh-CN.md)。[BFCL](env_service/environments/bfcl/README.zh-CN.md)与[Multi-Hop Reasoning](env_service/environments/multi_hop_reasoning/README.zh-CN.md)的快速入门指南独立于AppWorld论文配置单独提供。

### 借助仓库内置Skill开发新策略

本仓库附带可移植的[muse-development skill](skills/muse-development/SKILL.md)供AI编程助手遵循。在MUSE仓库根目录下输入以下提示词即可启动协作开发（详见[skill使用说明](skills/README.zh-CN.md)）：

```text
Read skills/muse-development/SKILL.md and follow it for this task.
Read docs/README.md, then inspect the current Git status and relevant code.
Implement the evolution strategy described in my next message.
Preserve the reference paper implementation and validate changes with --check-config and focused local checks.
```

## 🛠️ 进阶用法

### 手动执行与集群执行

运行 [`launch.sh`](launch.sh) 进行本地执行，也可将其作为调度器作业中的命令。参见[启动器指南](docs/launcher.zh-CN.md)。

通过环境变量提供跟踪器凭据：

```bash
export SWANLAB_API_KEY="..."
# or
export WANDB_API_KEY="..."
```

### 评估与调试产物

根据启用的组件，运行目录可能包含：

```text
outputs/records/<run_id>_MUSE/
├── resolved_config.json
├── resolved_config.yaml
├── run.log
├── evaluations/
│   └── evaluate_at_iteration_*.json
├── experience/
├── experience_bank/
├── general_principle/
├── principles/evolution/
├── tools/
├── supervision_generation/
├── metacognitive/
├── symbolic_delivery/
└── global_best/
```

上述目录完整留存了解析后的配置、带时间戳的运行日志（含进度条输出），以及候选生成、A/B验证、适用性判定、检索与冲突消解、运行时工具调用、合成任务筛选、模型采纳与全局最优配置回滚等全过程记录。

## 📄 文档

- **[文档索引](docs/index.zh-CN.md)**：完整MUSE框架的教程与子系统指南。
- **[快速开始](docs/tutorial/quick_start.zh-CN.md)**：配置模型并启动标准实验。
- **[配置指南](docs/tutorial/configuration.zh-CN.md)**：YAML层次结构、组件开关和运行时设置。
- **[扩展指南](docs/extending.zh-CN.md)**：YAML继承、插件注册与recipe/evolver示例。
- **[可选模块指南](docs/README.zh-CN.md)**：组件选择、工厂签名与状态契约。
- **[MUSE包指南](muse/README.zh-CN.md)**：简明源码树结构与扩展路径。
- **[环境服务接口](env_service/interface.md)**：环境服务的概念与接口。

### 模块入口导航

每个代码目录均提供配套的英文（`README.md`）与中文（`README.zh-CN.md`）指南，说明模块职责、接口契约、配置项与扩展边界：

| 入口 | 职责 |
| --- | --- |
| [launch.py](launch.py) | 加载并验证YAML，设置运行随机种子，构建并关闭所选引擎。 |
| [launch.sh](launch.sh) | 可选Shell启动入口，统一配置Conda、CUDA stubs、FlashInfer/Ray/NCCL环境变量与日志。 |
| [install.sh](install.sh) | 安装主要模型运行时和AppWorld环境。 |
| [config](config/README.zh-CN.md) | 论文预设配置与单独的原型扩展示例。 |
| [muse](muse/README.zh-CN.md) | 核心引擎、recipe、evolver、门控、监督生成、符号存储与权重训练器。 |
| [env_service](env_service/README.zh-CN.md) | AppWorld、BFCL、Multi-Hop Reasoning与自定义基准的环境服务适配器。 |
| [examples](examples/README.zh-CN.md) | 可执行插件模板，例如 `single_pass_recipe.py`。 |
| [scripts](scripts/README.zh-CN.md) | Multi-Hop Reasoning资产准备与环境验证脚本。 |
| [skills](skills/README.zh-CN.md) | 面向新进化策略开发的仓库内AI协作工作流。 |

## 🔮 路线图

- 将评估扩展到更多提供编程工具的交互环境。
- 改进符号资产和合成监督的跨环境可迁移性。
- 研究符号知识、监督与模型策略之间的长期协同进化。

## 📝 引用

如果MUSE或配套论文对你的研究有所帮助，欢迎引用：

```bibtex
@article{wu2026metacognitive,
  title={Metacognitive Unison Self-Evolution},
  author={Wu, Zongru and Qiu, Hongbo and Ren, Yi and Li, Bobo and Ju, Tianjie and Koa, Kelvin J. L. and Hsu, Wynne and Lee, Mong Li and Fei, Hao and Zhang, Zhuosheng and Liu, Gongshen and Wooldridge, Michael and Wu, Shengqiong},
  journal={arXiv preprint arXiv:2611.38731},
  year={2026}
}
```

## 🙏 致谢

MUSE借鉴了多个开源项目的思想与基础设施：

- [AgentEvolver](https://github.com/modelscope/AgentEvolver)：自提问与经验引导的智能体进化。
- [AppWorld](https://github.com/StonyBrookNLP/appworld)：提供编程工具的交互环境。
- [veRL](https://github.com/volcengine/verl)：分布式强化学习训练。
- [vLLM](https://github.com/vllm-project/vllm)：高吞吐量语言模型推理。
- [Hugging Face Transformers](https://github.com/huggingface/transformers)：模型与分词器基础设施。
- [Sentence Transformers](https://github.com/UKPLab/sentence-transformers)：嵌入与检索工具。

## 📜 许可证

本项目依据[GNU General Public License v3.0](LICENSE)发布。

## ⭐ Star历史

[![Star历史图](https://api.star-history.com/svg?repos=AgentEvolution-MUSE/MUSE&type=date&legend=top-left)](https://www.star-history.com/#AgentEvolution-MUSE/MUSE&type=date&legend=top-left)
