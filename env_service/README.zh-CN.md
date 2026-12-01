[English](README.md) | [简体中文](README.zh-CN.md)

# 环境服务与传输

通过HTTP服务对外暴露已注册的交互环境，并依托统一生命周期隔离各个任务实例。

## 目录

- [接口与职责](#接口与职责)
- [配置](#配置)
- [扩展方式](#扩展方式)
- [不变条件与验证](#不变条件与验证)
- [源码导航](#源码导航)
- [子模块](#子模块)
- [最小外部环境](#最小外部环境)

## 接口与职责

具体BaseEnv子类实现constructor(task_id, instance_id, params)、get_init_state、step、evaluate、get_info、close和静态get_query_list。Registry支持间接继承，拒绝名称冲突，允许重复注册同一类。

## 配置

env.params提供请求默认值，支持逐请求覆盖。env.custom_envs.ENV_SERVICE_PLUGINS是以逗号分隔的外部模块列表，在服务和每个Ray worker中导入。模块必须在环境安装中可导入。

## 扩展方式

在自己的包中使用@Registry.register("my_env")注册，实现生命周期，并提供调用python -m env_service.env_service --env my_env的启动脚本。已注册类可直接按名称解析，无需同名本地目录。在环境的Conda环境中安装该包，并确保worker可以访问。

注册与YAML示例见[扩展指南](../docs/extending.zh-CN.md)。

## 不变条件与验证

初始化返回state与info，step返回state、reward、is_terminated与info，evaluate返回数值分数。资源释放逻辑必须兼容仅完成部分初始化的实例。请分别测试任务划分、请求默认值、状态转移、资源清理与真实服务进程启动，切勿对会修改环境状态的请求盲目重试。

初始化失败或取消后，服务会释放已注册的 actor。释放流程在等待清理前取得 actor 所有权，即使环境关闭失败也会尝试终止 actor。单个实例清理失败后，清理流程继续处理其他实例。BFCL 评估遵循数值评分接口，AppWorld 状态转换错误则转为保留原始错误信息的观察。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [base.py](base.py) | `BaseEnv`. BaseEnv类模块。 |
| [env_client.py](env_client.py) | `safe_log`, `retry_call`, `EnvClient`, `LeakagePreventedEnvClient`, `main` |
| [env_service.py](env_service.py) | `ensure_env`, `import_and_register_env`, `ServiceRequest`, `EnvService`, `lifespan`, `cleanup_loop`. EnvService类及相关功能模块。 |
| [loading.py](loading.py) | `load_environment_class`. 按注册名称加载环境包，包括snake_case名称。 |
| [registry.py](registry.py) | `Registry`. 本模块包含训练环境的注册表。 |
| [trajectory.py](trajectory.py) | `Reward`, `Role`, `ToolCall`, `Message`, `ActionMessage`, `StateMessage` |

## 子模块

- [environments](environments/README.zh-CN.md)
- [launch_script](launch_script/README.zh-CN.md)
- [test_script](test_script/README.zh-CN.md)

## 最小外部环境

将以下内容保存为 `my_env_plugin.py`，置于环境服务及worker可访问、可导入的包中：

```python
from env_service.base import BaseEnv
from env_service.registry import Registry

@Registry.register("demo")
class DemoEnv(BaseEnv):
    def __init__(self, task_id=None, instance_id=None, params=None):
        self.task_id = task_id
        self.instance_id = instance_id
        self.done = False

    def get_init_state(self, params=None):
        return {"state": [{"role": "user", "content": "Reply done."}], "info": {}}

    def step(self, action, params=None):
        self.done = action.get("content", "").strip() == "done"
        return {"state": [{"role": "user", "content": "Accepted" if self.done else "Try again"}], "reward": float(self.done), "is_terminated": self.done, "info": {}}

    def evaluate(self, messages=None, params=None):
        return float(self.done)

    def get_info(self, messages=None, params=None):
        return {"task_id": self.task_id, "instance_id": self.instance_id}

    def close(self):
        return True

    @staticmethod
    def get_query_list(split="train", params=None):
        return [f"{split}_demo"]
```

服务入口为 `ENV_SERVICE_PLUGINS=my_env_plugin python -m env_service.env_service --env demo --portal 127.0.0.1 --port 8136`。MUSE配置应选择 `env.type: demo`、执行此命令的启动器以及 `agent.action_format: text`，并在实现相应环境适配器后启用演化组件。此最小示例用于演示传输契约。
