[English](README.md) | [简体中文](README.zh-CN.md)

# 环境进程管理

启动并监控所选服务，管理客户端/线程池，协调重启并释放实验拥有的资源。

## 接口与职责

MUSEEnvironmentManager(config)启动服务。get_env_profile(split)获取任务ID，rollout manager调用env_client。内置engine直接构造此管理器。

## 配置

env.type、port、server_ip、launch_script、conda_env_name、startup_timeout以及worker/重试限制控制启动。env.params提供请求默认值，env.custom_envs会传给子进程，其中包括ENV_SERVICE_PLUGINS。

## 扩展方式

添加新基准时应独立实现EnvService契约和启动器。不同的服务器管理或传输模型需通过engine直接集成。

注册与YAML示例见[扩展指南](../../docs/extending.zh-CN.md)。

## 不变条件与验证

生命周期假定在本地Linux中通过Bash/Conda管理服务。仅修改server_ip不会启用纯远程模式。清理范围须限于实验拥有的资源。测试启动失败、参数传递、释放及协调重启。

## 源码导航

以下为源码入口。请结合上述契约区分扩展API和实现辅助函数。

| 文件 | 入口 / 职责 |
| --- | --- |
| [__init__.py](__init__.py) | 包导出与兼容导入。 |
| [env_manager.py](env_manager.py) | `MUSEEnvironmentManager` |
