[English](README.md) | [简体中文](README.zh-CN.md)

# 环境启动脚本

这些Bash入口从仓库根目录启动AppWorld、BFCL或Multi-Hop Reasoning。第一个参数是服务端口。保留调用方提供的资产路径和环境变量。

## 添加启动器

解析脚本目录，切换至仓库根目录，导出所需PYTHONPATH，并使用exec启动服务。通过env.launch_script和env.conda_env_name选择脚本。外部实现可通过ENV_SERVICE_PLUGINS在服务及worker进程中导入。

## 现有脚本

- [appworld.sh](appworld.sh)：AppWorld和APPWORLD_ROOT。
- [bfcl.sh](bfcl.sh)：BFCL处理后任务、划分ID和评估器资产。
- [multi_hop_reasoning.sh](multi_hop_reasoning.sh)：Multi-Hop Reasoning监督进程和托管检索。

## 验证

对每个文件运行bash -n进行语法检查，并在对应Conda环境中启动真实Linux服务以验证依赖、数据与端口。清理逻辑应仅作用于当前启动的进程并保留现有凭据。
