[English](README.md) | [简体中文](README.zh-CN.md)

# 算法recipe

在engine服务之上定义演化策略。MUSERecipe保留论文的调度、评估和检查点仲裁。

## 接口与职责

recipe工厂不接收参数，返回实现evolve(engine)的对象。内置engine在evolution_once模式调用一次，在每次在线触发时调用，evaluation模式则跳过它。

## 配置

在recipe下注册，通过plugins导入模块，并选择engine.recipe。从engine.config读取实验参数。

## 扩展方式

复制examples/single_pass_recipe.py，并使用engine.evolve_component执行符号更新。通过run_full_evaluation评估，推进演化计数，记录last_evolve_iteration，并在成功一轮后重置触发窗口。修改接受规则或阶段顺序时使用新的recipe名称。

注册与YAML示例见[扩展指南](../../docs/extending.zh-CN.md)。

## 不变条件与验证

`MUSERecipe` 是具体的参考策略实现，复现论文结果时请保持其不变。开发自定义策略时应充分测试重复调用与失败路径，防止新产物覆盖先前轮次的记录。涉及模型权重更新的 `recipe` 必须妥善管理训练状态切换与持久化检查点发布。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | 演化recipe：现有engine服务之上的算法策略。 |
| [muse.py](muse.py) | `should_request_supervision_refresh`, `MUSERecipe`. 参考MUSE策略，保留阶段顺序和检查点仲裁。 |
