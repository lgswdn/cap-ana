# CaP 机械臂程序静态分析

在机器人运行前静态分析程序，预测整条机械臂可能经过的空间。

## Demo

[![retry](renders/grasp_retry/retry.jpg)](renders/grasp_retry/retry.mp4)

[![parcel](renders/parcel/parcel.jpg)](renders/parcel/parcel.mp4)

[![pick](renders/pick/pick.jpg)](renders/pick/pick.mp4)

## Quick Start

先安装 FFmpeg 和字体 Menlo、Avenir Next。

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

任选一个 demo 渲染，视频会保存到 [renders](renders) 目录。

```sh
python render.py retry
python render.py parcel
python render.py pick
```

三个 demo 共用 [渲染配置](showcase/render.toml)。`reference` 指定实体机械臂收到的反馈，`orange` 指定哪些轨迹用橙色显示。

[项目报告 (中文)](REPORT.md) / [Project Report (English)](REPORT_en.md)
