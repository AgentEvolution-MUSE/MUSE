[English](README.md) | [简体中文](README.zh-CN.md)

# Agent状态与推理

管理任务上下文、提示构建、符号管理器、模型交互及快照。

## 接口与职责

load_agent(config, type)使用规范化配置调用所选工厂。MUSEAgent提供reset、init_task_context、prepare_step、parse_step、feed_observation、cleanup_task、训练数据提取及快照/恢复方法。内置engine还直接使用其符号管理器、tokenizer和inference_runtime。

## 配置

agent.agent_type选择base、dp或已注册工厂。agent.action_format对AppWorld为python，对带标签的BFCL/Multi-Hop Reasoning动作为text。模型拓扑属于model_runtime，生成及上下文设置仍位于agent和context_manager。符号存储通过experience.type、general_principles.type和functional_toolset.type选择。配置节缺省、为null或enabled:false时，使用空读取/生命周期适配器，不加载其实现。仅启用工具的配置仍可惰性加载检索所需的独立嵌入提供器。

## 扩展方式

在agent类别下注册。若保留默认Agent的存储，可继承它。结构根本不同的Agent应搭配自定义engine与rollout manager。更换动作协议时，须保持已执行动作、保存的上下文和训练响应之间的对应关系。text_action移除思考内容，但保留工具/答案标签。

注册与YAML示例见[扩展指南](../../docs/extending.zh-CN.md)。

## 不变条件与验证

按rollout UID严格隔离任务状态，任务结束后及时清理，并对可变符号状态做快照备份。仅封装远程生成API无法满足默认engine契约。接入GPU联调前，请先在本地测试动作解析、逐任务清理与快照保存/恢复流程。

训练样本长度检查读取轨迹记录中的 `prompt_ids` 和 `response_ids`，同时保留外部调用方的旧字段别名。样本超过 `context_manager.max_model_len` 时丢弃该轨迹，并释放任务上下文。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | `load_agent`. 惰性公开Agent导出。 |
| [action_codecs.py](action_codecs.py) | `text_action`. 供接收助手文本的环境使用的动作传输辅助函数。 |
| [base_agent.py](base_agent.py) | `extract_final_answer`, `output_parsing`, `MUSEAgent` |
| [dp_agent.py](dp_agent.py) | `MUSEDPAgent`. 统一异步MUSE Agent的兼容名称。 |
| [inference_runtime.py](inference_runtime.py) | `SyncAgentInferenceAdapter`, `StandaloneAsyncVLLMRuntime`, `AgentInferenceRuntime`. Agent管理的共享或独立异步vLLM推理访问。 |
