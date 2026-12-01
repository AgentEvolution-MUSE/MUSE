[English](README.md) | [简体中文](README.zh-CN.md)

# 算法扩展示例

提供小型可执行插件，用于开发新的演化算法，无需修改论文recipe。

## 接口与职责

SinglePassRecipe.evolve通过engine.evolve_component调用已启用的符号组件，执行评估、推进计数器并重置在线触发窗口。

## 配置

config/examples/single_pass.yaml导入examples.single_pass_recipe并选择single_pass。它禁用权重更新，采用checkpoint模式的独立推理。

## 扩展方式

复制模块，注册新名称并创建独立YAML。工厂不接收参数，并在evolve中读取engine.config。显式定义失败和重复调用的语义。

注册与YAML示例见[扩展指南](../docs/extending.zh-CN.md)。

## 不变条件与验证

此示例在独立注册名称下演示自定义调度逻辑，并保持内置注册名称不变。提交服务器运行前，先验证连续两次调用时的计数器重置、窗口重置与产物标识是否正确。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [single_pass_recipe.py](single_pass_recipe.py) | `SinglePassRecipe`. 示例插件：将每个启用的符号组件运行一次，然后评估。 |
