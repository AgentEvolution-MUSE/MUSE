[English](README.md) | [简体中文](README.zh-CN.md)

# 共享数据模式与上下文兼容

本目录存放当前代码持续依赖的任务/轨迹数据模式、对话上下文管理器及数值辅助函数。`legacy` 目录名反映包的历史沿革，其中模块仍处于活跃维护状态。

## 接口与职责

Agent、rollout manager和训练消费者依赖子包context_manager与schema。

## 配置

上下文设置位于context_manager，任务记录携带环境与评估器元数据。

## 扩展方式

替换表示之前，先围绕现有契约适配消费者。模式迁移必须同步更新Agent、rollout载荷、数据整理和持久化。

注册与YAML示例见[扩展指南](../../docs/extending.zh-CN.md)。

## 不变条件与验证

不要仅因模块名为legacy就删除它。保持存储记录兼容，并在迁移时测试上下文预算和序列化。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |

## 子模块

- [context_manager](context_manager/README.zh-CN.md)
- [schema](schema/README.zh-CN.md)
- [utils](utils/README.zh-CN.md)
