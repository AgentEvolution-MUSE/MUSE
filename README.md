[English](README.md) | [简体中文](README.zh-CN.md)

<h1 align="center">
  <img src="docs/imgs/muse_icon.png" alt="MUSE Icon" width="46" align="absmiddle"> MUSE
</h1>

<h3 align="center">Metacognitive Unison Self-Evolution</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2611.38731"><img src="https://img.shields.io/badge/arXiv-2611.38731-b31b1b?logo=arxiv&logoColor=white" alt="arXiv Paper"></a>
  <a href="https://huggingface.co/papers/2611.38731"><img src="https://img.shields.io/badge/Hugging_Face-Paper-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face Paper"></a>
  <a href="https://agentevolution-muse.github.io/"><img src="https://img.shields.io/badge/Project-Page-green?logo=githubpages&logoColor=white" alt="Project Page"></a>
  <a href="#-citation"><img src="https://img.shields.io/badge/Citation-BibTeX-orange?logo=googlescholar&logoColor=white" alt="Citation"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11+-blue" alt="Python Version"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-black" alt="License"></a>
  <a href="./muse/README.md"><img src="https://img.shields.io/badge/docs-package_guide-blue?logo=markdown" alt="Documentation"></a>
  <a href="https://github.com/AgentEvolution-MUSE/MUSE"><img src="https://img.shields.io/github/stars/AgentEvolution-MUSE/MUSE?style=social" alt="GitHub Stars"></a>
</p>

https://github.com/user-attachments/assets/39a4cf9b-ec32-4279-9215-7ae0f3f632fc

**MUSE** (Metacognitive Unison Self-Evolution) is a prototype targeting Stage-4 capabilities of metacognitive self-evolution. It monitors interaction history, diagnoses capability gaps, constructs supplementary supervision, and coordinates updates to model weights, experiences, principles, and tools across successive evolution rounds.

The accompanying [paper](https://arxiv.org/abs/2611.38731) formalizes agent evolution through a six-component evolutionary strategy and a five-stage spectrum. This release implements the MUSE prototype on [APPWorld](https://github.com/StonyBrookNLP/appworld), evaluating Qwen3.5-9B for the full pipeline and Qwen3.5-27B for fixed-weight symbolic comparisons, while providing modular plugin extension points for developing new evolution strategies.

## 🚀 News

- **[2026-12-01]** Technical report released on [arXiv](https://arxiv.org/abs/2611.38731) and [Hugging Face Papers](https://huggingface.co/papers/2611.38731): *Metacognitive Unison Self-Evolution* (arXiv:2611.38731).
- **[2026-12-01]** Project page launched at [agentevolution-muse.github.io](https://agentevolution-muse.github.io/).
- **[2026-12-01]** Initial open-source release of the MUSE codebase at [AgentEvolution-MUSE/MUSE](https://github.com/AgentEvolution-MUSE/MUSE), including standalone experiment profiles and plugin extension guides.

## 📑 Table of Contents

- [🚀 News](#-news)
- [📑 Table of Contents](#-table-of-contents)
- [🌈 Agent Evolution Spectrum](#-agent-evolution-spectrum)
- [🔄 Self-Evolution Framework](#-self-evolution-framework)
- [🔧 Architecture Design](#-architecture-design)
- [🌟 Benchmark Performance](#-benchmark-performance)
  - [RQ1: Overall Adaptivity](#rq1-overall-adaptivity)
  - [RQ2: Component Contributions and Joint Adaptation](#rq2-component-contributions-and-joint-adaptation)
  - [RQ3: Supplementary Supervision Effectiveness](#rq3-supplementary-supervision-effectiveness)
  - [RQ4: Metacognitive Gating and Evolutionary Efficiency](#rq4-metacognitive-gating-and-evolutionary-efficiency)
  - [RQ5: Continuous Evolution and Performance Stability](#rq5-continuous-evolution-and-performance-stability)
- [🚀 Quick Start](#-quick-start)
  - [Step 1. Requirements](#step-1-requirements)
  - [Step 2. Install Dependencies](#step-2-install-dependencies)
  - [Step 3. Set Up the Environment Service](#step-3-set-up-the-environment-service)
  - [Step 4. Configure Paths and Download Models](#step-4-configure-paths-and-download-models)
  - [Step 5. Begin Evolution](#step-5-begin-evolution)
- [🧩 Experiment Profiles](#-experiment-profiles)
- [🧱 Build on the Prototype](#-build-on-the-prototype)
  - [Strategy-to-Plugin Extension Map](#strategy-to-plugin-extension-map)
  - [Develop New Strategies with the Repository Skill](#develop-new-strategies-with-the-repository-skill)
- [🛠️ Advanced Usage](#️-advanced-usage)
  - [Manual and Cluster Execution](#manual-and-cluster-execution)
  - [Evaluation and Debug Artifacts](#evaluation-and-debug-artifacts)
- [📄 Documentation](#-documentation)
  - [Module Entry Points](#module-entry-points)
- [🔮 Roadmap](#-roadmap)
- [📝 Citation](#-citation)
- [🙏 Acknowledgements](#-acknowledgements)
- [📜 License](#-license)
- [⭐ Star History](#-star-history)

## 🌈 Agent Evolution Spectrum

The Five-Stage Evolutionary Spectrum specifies cumulative capability requirements across **evolutionary autonomy**, **supervision autonomy**, and **optimization scope and coordination**. Each stage retains the foundational capabilities of preceding stages:

<p align="center">
  <img src="docs/imgs/evolution_spectrum.png" alt="Five-Stage Agent Evolution Spectrum" width="95%">
  <br>
  <em>Cumulative capability requirements across the Five-Stage Evolutionary Spectrum.</em>
</p>

| Evolution 1.0 | Evolution 2.0 | Evolution 3.0 | **Evolution 4.0** | Evolution 5.0 |
| --- | --- | --- | --- | --- |
| Human-Engineered Maintenance | Interaction-Driven Accumulation | Partial Self-Evolution | **Metacognitive Self-Evolution** | Recursive Meta-Evolution |

MUSE targets Stage-4 capabilities through three mechanisms:

| Dimension | MUSE mechanism |
| --- | --- |
| **Evolutionary autonomy** | **Metacognitive gating** determines when to evolve, diagnoses capability gaps from longitudinal interaction evidence, and selects components for refinement. |
| **Supervision autonomy** | **Interaction-grounded self-supervision** constructs supplementary tasks and outcome rewards from environmental evidence. Prefix-potential assessments supply process supervision for oracle and synthetic tasks. |
| **Optimization scope and coordination** | **Coordinated component evolution** combines inner-component refinement with inter-component synchronization across model weights and symbolic assets. |

## 🔄 Self-Evolution Framework

Formalizing the agent system as $A = \Theta \cup \Psi \cup \Phi$ (parametric cognitive core $\Theta$, explicit symbolic assets $\Psi$, and operational hyperparameters $\Phi$), the framework models continuous adaptation as an evolutionary strategy $\mathcal{S}: \mathcal{A} \times \mathcal{E} \times \mathcal{H} \rightarrow \mathcal{A}$, decomposed into a general six-component structure:

$$
\mathcal{S}=\langle \Delta,\mathcal{C},\mathcal{M},\Gamma,\mathcal{O},\mathcal{B}\rangle
$$

Independent of any specific algorithm, the six elements specify distinct functional roles:

- **Supervision Generator ($\Delta$)**: Characterizes how learning signals $\delta_t = \Delta(A_t, E_t, H_t)$ are acquired or synthesized, spanning external oracles, evaluative feedback, or evidence accumulated during agent-environment interaction.
- **Optimization Scope ($\mathcal{C}$)**: Specifies the admissible space of evolvable agent components $\mathcal{C} \subseteq A$, characterizing *what can evolve* across parametric, symbolic, and operational structures.
- **Evolutionary Optimizer ($\mathcal{M}$)**: Produces updated configurations $\hat{C}_t^{\mathrm{sel}} = \mathcal{M}(A_t, C_t^{\mathrm{sel}}, \delta_t)$ for the selected component subset, characterizing *how* adaptation proceeds within a round.
- **Evolutionary Gating ($\Gamma$)**: Maps the current agent, environment, and interaction history to an activation decision and target component subset $\Gamma(A_t, E_t, H_t) = (\gamma_{\mathrm{act}}, C_t^{\mathrm{sel}})$, determining *when* evolution activates and *which* components update.
- **Evolutionary Objective ($\mathcal{O}$)**: Defines the quantitative evaluation mapping $\mathcal{O}: \mathcal{A} \times \mathcal{E} \rightarrow \mathbb{R}$ assessing adaptation progress and guiding candidate selection.
- **Boundary Constraint ($\mathcal{B}$)**: Specifies deployment requirements governing agent updates and resulting behavior, including safety, alignment, and capability retention.

Separating optimization scope $\mathcal{C}$ from gating $\Gamma$ decouples architectural adaptation capacity from per-round evolutionary control, allowing a strategy to support multi-component adaptation while activating only the required subset in each round.

## 🔧 Architecture Design

**MUSE** instantiates the abstract six-component framework as a Stage-4 prototype for metacognitive self-evolution:

<p align="center">
  <img src="docs/imgs/overview.png" alt="MUSE Macroscopic Architecture" width="95%">
  <br>
  <em>Macroscopic architecture of the MUSE framework.</em>
</p>

| Framework element | MUSE instantiation |
| --- | --- |
| **Supervision Generator ($\Delta$)** | Combines oracle supervision with interaction-grounded self-supervision that synthesizes supplementary tasks and outcome rewards, alongside prefix-potential process supervision for both oracle and synthetic tasks. |
| **Optimization Scope ($\mathcal{C}$)** | Spans parametric model weights ($\theta_{\mathrm{model}} \in \Theta$) and three explicit symbolic stores in $\Psi$: experience bank ($K_{\mathrm{exp}}$), general principles ($P_{\mathrm{sys}}$), and functional toolsets ($T_{\mathrm{tool}}$). |
| **Evolutionary Optimizer ($\mathcal{M}$)** | Coordinates **inner-component refinement** (updating each selected symbolic store or internalizing capabilities into model weights via reinforcement learning) with **inter-component synchronization** (distilling high-utility experiences into general principles, resolving cross-asset conflicts during retrieval injection, and pruning redundant scaffolding after closed-book mastery checks). |
| **Evolutionary Gating ($\Gamma$)** | **Metacognitive gating** monitors longitudinal deployment evidence, diagnoses capability gaps, decides when to trigger evolution, and routes updates to a targeted subset $C_t^{\mathrm{sel}} \subseteq \mathcal{C}$. |
| **Evolutionary Objective ($\mathcal{O}$)** | Evaluates candidate configurations on task success rate, mean score, and interaction efficiency to guide promotion or rollback to the global best checkpoint. |
| **Boundary Constraint ($\mathcal{B}$)** | Supports capability retention during parametric updates through task-specific historical trajectory replay. |

Component-specific verification assesses proposed symbolic assets before admission, and subsequent evaluation measures the task performance of the combined agent configuration. Package-level boundaries and extension contracts are documented in the **[MUSE Package Guide](muse/README.md)**.

## 🌟 Benchmark Performance

The following results summarize the five research questions (RQ1 to RQ5) from the [MUSE paper](https://arxiv.org/abs/2611.38731) on APPWorld. The main experiments evaluate Qwen3.5-9B on all 168 `test_normal` tasks over a maximum of eight evolution rounds, where `test_normal` serves as the proxy operating environment whose trajectories support metacognitive diagnosis and whose scores guide configuration selection.

**Best SR** denotes the highest success rate within the observation horizon, including the initial agent at round 0. **Final SR** reports the last candidate in the horizon. **Avg. Steps** averages interaction steps across all evaluated tasks for the earliest instance attaining Best SR. **Evo-AUC** is the signed trapezoidal improvement over the initial agent, normalized by the eight-round horizon and expressed in percentage points. See [Experiment Profiles](#-experiment-profiles) and the [configuration inventory](config/README.md) for profile names and settings.

### RQ1: Overall Adaptivity

Continuous evolution with MUSE raises task success rate and reduces average interaction steps relative to the initial policy and representative baselines. Starting from Qwen3.5-9B at 30.35% SR, MUSE reaches 54.76% Best SR (+24.41 percentage points) within eight rounds while lowering average interaction steps from 20.66 to 16.91.

| Method | Best SR (%) | SR improvement (pp) | Avg. Steps |
| --- | ---: | ---: | ---: |
| Base Model | 30.35 | 0.00 | 20.66 |
| Reflexion | 31.55 | 1.20 | 20.80 |
| MemP | 32.74 | 2.39 | 20.60 |
| ReasoningBank | 33.33 | 2.98 | 20.60 |
| SkillMentor | 41.07 | 10.72 | 18.50 |
| Vanilla GRPO | 44.64 | 14.29 | 18.83 |
| **MUSE** | **54.76** | **24.41** | **16.91** |

This repository supplies all MUSE variants, Vanilla GRPO, and the Base Model evaluations. The four external fixed-weight baselines require their respective implementations.

### RQ2: Component Contributions and Joint Adaptation

Coordinated symbolic and parametric updates outperform single-channel adaptation on oracle tasks without metacognitive gating. With fixed Qwen3.5-27B weights, combined symbolic refinement raises Best SR from 61.91% to 72.62% while lowering average steps from 17.97 to 16.54. At 9B, joint symbolic and parametric refinement reaches 54.76% Best SR and 51.19% Final SR, exceeding parametric refinement alone at 48.21% Best SR and 47.61% Final SR.

<p align="center">
  <img src="docs/imgs/rq2_symbolic_evolution.png" alt="Symbolic Evolution on Qwen3.5-9B and Qwen3.5-27B" width="95%">
  <br>
  <em>Fixed-weight symbolic evolution across rounds on APPWorld with Qwen3.5-9B (left) and Qwen3.5-27B (right).</em>
</p>

| Setting (Qwen3.5-9B, Oracle Tasks) | Symbolic ($\Psi$) | Parametric ($\Theta$) | Best SR (%) | Final SR (%) | Evo-AUC | Avg. Steps |
| --- | :---: | :---: | ---: | ---: | ---: | ---: |
| Base Model | $\times$ | $\times$ | 30.35 | 30.35 | 0.00 | 20.66 |
| MUSE (Symbolic) | $\checkmark$ | $\times$ | 36.90 | 33.33 | 1.97 | 19.69 |
| Vanilla GRPO | $\times$ | $\checkmark$ | 44.64 | 44.04 | 10.83 | 18.83 |
| MUSE (Parametric) | $\times$ | $\checkmark$ | 48.21 | 47.61 | 12.91 | 17.48 |
| **MUSE (Joint)** | $\checkmark$ | $\checkmark$ | **54.76** | **51.19** | **20.28** | **15.20** |

### RQ3: Supplementary Supervision Effectiveness

Interaction-grounded synthetic tasks improve parametric adaptation across oracle regimes, while their effect on joint adaptation depends on oracle availability. Under the nominal 25% oracle condition (22 of 90 training tasks), supplementary synthetic tasks raise Best SR from 45.83% to 47.61% for MUSE (Parametric) and from 45.83% to 49.40% for MUSE (Joint). With all 90 oracle tasks available, supplementary synthetic tasks raise parametric Best SR from 48.21% to 54.76%, whereas joint Best SR moves from 54.76% to 52.38%.

| Adaptation Regime | Task Source | Prefix Potential | Best SR (%) | Final SR (%) | Evo-AUC | Avg. Steps |
| --- | --- | :---: | ---: | ---: | ---: | ---: |
| Parametric (100% Oracle) | Oracle (Vanilla GRPO) | $\times$ | 44.64 | 44.04 | 10.83 | 18.83 |
| Parametric (100% Oracle) | Oracle | $\checkmark$ | 48.21 | **47.61** | 12.91 | 17.48 |
| Parametric (100% Oracle) | Oracle + Synthetic | $\checkmark$ | **54.76** | 42.26 | **14.21** | **16.70** |
| Parametric (25% Oracle) | Oracle | $\checkmark$ | 45.83 | 39.88 | 10.94 | 19.34 |
| Parametric (25% Oracle) | Oracle + Synthetic | $\checkmark$ | **47.61** | **47.61** | **12.17** | **17.39** |
| Joint (100% Oracle) | Oracle | $\checkmark$ | **54.76** | 51.19 | **20.28** | **15.20** |
| Joint (100% Oracle) | Oracle + Synthetic | $\checkmark$ | 52.38 | **51.78** | 16.30 | 17.52 |
| Joint (25% Oracle) | Oracle | $\checkmark$ | 45.83 | **45.23** | **11.72** | 18.93 |
| Joint (25% Oracle) | Oracle + Synthetic | $\checkmark$ | **49.40** | **45.23** | 11.57 | **18.34** |

### RQ4: Metacognitive Gating and Evolutionary Efficiency

Metacognitive gating attains the highest peak success rate while lowering exploration rollout cost relative to Always-on gating. All three gating settings retain supplementary supervision and model updates in every round. Exploration rollouts count fresh trajectories collected for symbolic and model refinement, excluding evaluation, historical replay, supervision construction, and additional verification.

<p align="center">
  <img src="docs/imgs/rq4_metacognitive_gating.png" alt="Metacognitive Gating Exploration Rollouts and Efficiency" width="95%">
  <br>
  <em>Exploration rollouts per round (left) and task success rate against cumulative exploration rollouts (right) across gating mechanisms.</em>
</p>

| Gating | Best SR (%) | Final SR (%) | Evo-AUC | Exploration rollouts | Rollout reduction (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always-on | 52.38 | **51.78** | 16.30 | 31,208 | 0.00 |
| Random | 51.79 | 51.19 | **18.13** | **21,960** | **29.63** |
| **Metacognitive** | **54.76** | 46.42 | 15.96 | 22,112 | 29.15 |

Metacognitive gating reaches 54.76% Best SR with 29.15% fewer exploration rollouts than Always-on gating. Always-on gating records the highest Final SR at 51.78%, and Random gating records the highest Evo-AUC at 18.13 in this comparison.

### RQ5: Continuous Evolution and Performance Stability

Successive evolution rounds extend capability improvements beyond the initial update, while long-horizon retention varies across configurations. On oracle tasks, MUSE (Joint) maintains SR between 51.19% and 54.76% from round 2 through round 8, achieving an Evo-AUC of 20.28. With oracle and synthetic tasks, MUSE and MUSE (Parametric) both attain 54.76% Best SR, with MUSE retaining higher Final SR at 46.42% compared with 42.26% for MUSE (Parametric). The decline observed in MUSE after rounds 4 and 5 highlights sustained retention during continued refinement as an open direction for future evolutionary strategies.

<p align="center">
  <img src="docs/imgs/rq5_continuous_evolution.png" alt="Continuous Evolution Trajectories on APPWorld" width="95%">
  <br>
  <em>Roundwise task success rates on APPWorld with Qwen3.5-9B under oracle tasks only (left) and oracle plus synthetic tasks (right).</em>
</p>

## 🚀 Quick Start

> For full setup, configuration, and secondary development walkthroughs, see the **[Documentation Index](docs/index.md)**, **[Installation Guide](docs/tutorial/install.md)**, **[Quick Start Tutorial](docs/tutorial/quick_start.md)**, **[Configuration Guide](docs/tutorial/configuration.md)**, **[Launcher Guide](docs/launcher.md)**, and **[Extension Guide](docs/extending.md)**.

### Step 1. Requirements

The reference environment targets:

- Linux
- Python 3.11
- Conda
- NVIDIA GPUs with CUDA 12.8
- a multi-GPU node for the provided tensor-parallel training profiles

Exact memory requirements depend on the policy model, context length, rollout concurrency, and enabled components.

### Step 2. Install Dependencies

Clone the repository and run the project-pinned installation script:

```bash
git clone https://github.com/AgentEvolution-MUSE/MUSE.git
cd MUSE
bash install.sh
conda activate qwen35
```

The installation script configures the reference CUDA, vLLM, veRL, FlashAttention, and AppWorld stack. Because these packages are sensitive to GPU and cluster environments, review [`install.sh`](install.sh) before running it on a new system. Set `VLLM_WHL_URL` before running the script if a custom wheel mirror is preferred.

### Step 3. Set Up the Environment Service

`install.sh` already sets up AppWorld. Run this step separately only if that installation step was skipped or needs to be repeated:

```bash
cd env_service/environments/appworld
bash setup.sh
cd ../../..
```

Environment launch and health management are controlled by the `env` section of each experiment YAML.

### Step 4. Configure Paths and Download Models

```bash
export MUSE_MODEL_ROOT=/path/to/models
export MUSE_OUTPUT_ROOT=/path/to/outputs
bash download_model.sh
# For the 27B symbolic experiments:
# bash download_model.sh Qwen/Qwen3.5-27B
```

Defaults are `<repository>/models` and `<repository>/outputs`. YAML path variables are resolved by the launcher and configuration loader. The AppWorld service discovers Conda on PATH, and `env.conda_activate_path` is needed only when specifying an explicit activation script. Configure tracker credentials through `SWANLAB_API_KEY` or `WANDB_API_KEY` and set your own tracker workspace.

### Step 5. Begin Evolution

All experiments share the same launcher:

```bash
python launch.py \
  --config config/muse.yaml \
  --check-config

python launch.py \
  --config config/muse.yaml
```

`--check-config` validates configuration and the environment launch path before runtime startup. GPU execution requires the installed models and APPWorld data.

For a background run:

```bash
mkdir -p RunningLogs
nohup python launch.py \
  --config config/muse.yaml \
  > RunningLogs/muse.log 2>&1 &
```

Alternatively, launch through [`launch.sh`](launch.sh), which handles Conda activation, CUDA stubs, `FLASHINFER_JIT_DIR`, `RAY_TMPDIR`, `NCCL_*`, `TOKENIZERS_PARALLELISM`, and automatic log naming:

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

Each run creates a timestamped directory under the configured `engine.record_dir`, set to `${MUSE_OUTPUT_ROOT}/records` in the release profiles.

## 🧩 Experiment Profiles

See the [configuration inventory](config/README.md) for component settings across each profile family.

The top-level [`config/muse.yaml`](config/muse.yaml) launches the full MUSE pipeline directly. Paper profiles for Qwen3.5-9B are organized by research question under [`config/appworld/qwen35_9b`](config/appworld/qwen35_9b):

| Profile | Enabled research path |
| --- | --- |
| `muse.yaml` (`config/muse.yaml`) | Full MUSE (metacognitive gating, supplementary supervision, and joint evolution) |
| `base_model.yaml` | Base Model evaluation without evolution |
| `vanilla_grpo.yaml` | Vanilla GRPO baseline |
| `components/experience.yaml` | Experience refinement ($K_{\mathrm{exp}}$) |
| `components/toolset.yaml` | Functional-toolset refinement ($T_{\mathrm{tool}}$) |
| `components/experience_principle.yaml` | Experience and principle refinement ($K_{\mathrm{exp}} \cup P_{\mathrm{sys}}$) |
| `components/muse_symbolic.yaml` | MUSE (Symbolic) on oracle tasks |
| `components/muse_parametric.yaml` | MUSE (Parametric) with prefix-potential supervision on oracle tasks |
| `components/muse_joint.yaml` | MUSE (Joint) on oracle tasks |
| `supervision/muse_parametric_synthetic.yaml` | Parametric evolution with oracle and synthetic tasks |
| `supervision/muse_joint_synthetic.yaml` | Joint evolution with oracle and synthetic tasks |
| `supervision/oracle25_*.yaml` | RQ3 25% limited-oracle comparisons (4 profiles) |
| `gating/always_on.yaml` | RQ4 Always-on gating baseline |
| `gating/random_gating.yaml` | RQ4 Random gating with matched component activation counts |

Qwen3.5-27B fixed-weight symbolic profiles are located in [`config/appworld/qwen35_27b`](config/appworld/qwen35_27b), and recipe extension templates live in [`config/examples`](config/examples).

The component combination is controlled by the `engine.evolve_*` flags and subsystem enable settings. Runtime sections include:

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

## 🧱 Build on the Prototype

MUSE serves as a reusable prototype for developing new agent evolution strategies while retaining the reference paper implementation. Register a custom plugin module under YAML `plugins` and select it at the narrowest compatible boundary.

### Strategy-to-Plugin Extension Map

| Strategy element | Registry category | YAML selector | Reference guide |
| --- | --- | --- | --- |
| Gating and routing ($\Gamma$) | `metacognitive_gating` | `metacognitive_gating.type` | [metacognitive_gating](muse/metacognitive_gating/README.md) |
| Supervision generation ($\Delta$) | `supervision_generator` | `supervision_generator.type` | [supervision_generator](muse/supervision_generator/README.md) |
| Symbolic stores ($\mathcal{C}$) | `experience`, `principle`, `toolset` | `<section>.type` | [optional components](docs/README.md) |
| Parametric trainer ($\mathcal{C}$) | `model_weight_trainer` | `model_weight_trainer.type` | [model_weight_trainer](muse/model_weight_trainer/README.md) |
| Component update policy ($\mathcal{M}$) | `evolver` | `engine.evolvers.<slot>` | [evolvers](muse/evolvers/README.md) |
| Round orchestration ($\mathcal{M}$) | `recipe` | `engine.recipe` | [recipes](muse/recipes/README.md), [single-pass example](examples/single_pass_recipe.py) |
| Interaction and environment | `agent`, `rollout_manager`, `engine` | `agent.agent_type`, `engine.rollout_manager`, `engine.engine_type` | [env_service](env_service/README.md), [extending](docs/extending.md) |

Omitted symbolic sections skip manager construction, and shared inference stays separate from weight optimization. See [the optional component guide](docs/README.md) for factory signatures, configuration defaults, and state contracts. [BFCL](env_service/environments/bfcl/README.md) and [Multi-Hop Reasoning](env_service/environments/multi_hop_reasoning/README.md) quick starts are available separately from the AppWorld paper presets.

### Develop New Strategies with the Repository Skill

This repository includes a portable [muse-development skill](skills/muse-development/SKILL.md) for AI coding assistants. Start from the MUSE checkout with the following prompt (see [skill usage](skills/README.md) for details):

```text
Read skills/muse-development/SKILL.md and follow it for this task.
Read docs/README.md, then inspect the current Git status and relevant code.
Implement the evolution strategy described in my next message.
Preserve the reference paper implementation and validate changes with --check-config and focused local checks.
```

## 🛠️ Advanced Usage

### Manual and Cluster Execution

Run [`launch.sh`](launch.sh) for local execution and as the command inside a scheduler job. See the [launcher guide](docs/launcher.md).

Supply tracker credentials through environment variables:

```bash
export SWANLAB_API_KEY="..."
# or
export WANDB_API_KEY="..."
```

### Evaluation and Debug Artifacts

Depending on the enabled components, a run directory may contain:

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

These records support inspecting resolved settings, full timestamped runtime logs (including progress bars), candidate generation, A/B verification, applicability decisions, retrieval and conflict resolution, runtime tool invocation, synthetic-task filtering, model promotion, and global-best restoration.

## 📄 Documentation

- **[Documentation Index](docs/index.md)**: Tutorials and subsystem guides for the full MUSE framework.
- **[Quick Start](docs/tutorial/quick_start.md)**: Configure models and launch a canonical experiment.
- **[Configuration Guide](docs/tutorial/configuration.md)**: YAML hierarchy, component switches, and runtime settings.
- **[Extension Guide](docs/extending.md)**: YAML inheritance, plugin registration, and recipe/evolver examples.
- **[Optional Module Guide](docs/README.md)**: Component selection, factory signatures, and state contracts.
- **[MUSE Package Guide](muse/README.md)**: Compact source-tree map and extension routes.
- **[Environment Service Interface](env_service/interface.md)**: Environment-service concepts and interfaces.

### Module Entry Points

Every code directory provides paired English (`README.md`) and Chinese (`README.zh-CN.md`) guides covering ownership, interfaces, configuration, and extension boundaries:

| Entry | Responsibility |
| --- | --- |
| [launch.py](launch.py) | Load and validate YAML, seed the run, construct the selected engine, and close it. |
| [launch.sh](launch.sh) | Optional shell launcher with Conda, CUDA stubs, FlashInfer/Ray/NCCL environment setup, and logging. |
| [install.sh](install.sh) | Install the main model runtime and the AppWorld environment. |
| [config](config/README.md) | Paper presets and separate prototype extension examples. |
| [muse](muse/README.md) | Core engine, recipes, evolvers, gating, supervision, stores, and trainers. |
| [env_service](env_service/README.md) | Environment service adapters for AppWorld, BFCL, Multi-Hop Reasoning, and custom benchmarks. |
| [examples](examples/README.md) | Executable plugin templates such as `single_pass_recipe.py`. |
| [scripts](scripts/README.md) | Asset preparation and verification utilities for Multi-Hop Reasoning. |
| [skills](skills/README.md) | Repository-local AI development workflow for new evolution strategies. |

## 🔮 Roadmap

- Extend evaluation to additional interactive environments with programmatic tools.
- Improve cross-environment portability of symbolic assets and synthetic supervision.
- Study long-horizon co-evolution among symbolic knowledge, supervision, and model policy.

## 📝 Citation

If you find MUSE or the accompanying paper helpful in your research, please consider citing:

```bibtex
@article{wu2026metacognitive,
  title={Metacognitive Unison Self-Evolution},
  author={Wu, Zongru and Qiu, Hongbo and Ren, Yi and Li, Bobo and Ju, Tianjie and Koa, Kelvin J. L. and Hsu, Wynne and Lee, Mong Li and Fei, Hao and Zhang, Zhuosheng and Liu, Gongshen and Wooldridge, Michael and Wu, Shengqiong},
  journal={arXiv preprint arXiv:2611.38731},
  year={2026}
}
```

## 🙏 Acknowledgements

MUSE builds on ideas and infrastructure from several open-source projects:

- [AgentEvolver](https://github.com/modelscope/AgentEvolver): self-questioning and experience-guided agent evolution.
- [AppWorld](https://github.com/StonyBrookNLP/appworld): interactive environment with programmatic tools.
- [veRL](https://github.com/volcengine/verl): distributed reinforcement-learning training.
- [vLLM](https://github.com/vllm-project/vllm): high-throughput language-model inference.
- [Hugging Face Transformers](https://github.com/huggingface/transformers): model and tokenizer infrastructure.
- [Sentence Transformers](https://github.com/UKPLab/sentence-transformers): embedding and retrieval utilities.

## 📜 License

This project is released under the [GNU General Public License v3.0](LICENSE).

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=AgentEvolution-MUSE/MUSE&type=date&legend=top-left)](https://www.star-history.com/#AgentEvolution-MUSE/MUSE&type=date&legend=top-left)
