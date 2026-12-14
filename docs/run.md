# 复现实验

> 这是分阶段的实验记录。Git 副本请从[仓库运行指南](../README.md)开始。下文涉及整套历史封存清单、盲评包或原图的命令仅适用于对应完整归档。生成命令请在独立工作区运行。

在 Linux、Python 3.12、四张 L40 上验证。单卡也能分批完成，延迟会受服务器负载影响。项目根目录包含全部脚本。模型、环境和原尺寸 PNG 放在独立实验目录。不要在其他项目目录运行。

## 新环境

先阅读 [SD3.5 Medium 许可](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium/blob/main/LICENSE.md) 和 [TensorArt 控制器说明](https://huggingface.co/tensorart/SD3.5M-Controlnet-Canny)。准备约 40 GiB 以上可用磁盘空间存放权重、环境、临时缓存与结果。下载脚本仅请求公开文件，按 configs 下的清单检查 SHA-256，不提交访问申请。源仓库变化导致哈希不符时应核查版本。已准备好的远端目录只需激活 .venv。

```bash
python3 -m venv .venv
source .venv/bin/activate
mkdir -p logs results cache
PIP_CACHE_DIR="$PWD/cache/pip" python -m pip install -r requirements.lock
python data/verify.py
python scripts/fetch.py base control siglip --workers 5 --parts 3
python -m unittest discover -s tests
python -m scripts.gaussian >results/gaussian.csv
```

可选硬件自检需 CUDA 开发工具和 cuBLAS。使用 1024 分辨率下 4096 个图像 token、CFG 双分支对应的矩阵形状，只测一个投影算子。每卡每种精度各预热 20 次、计时 100 次。此数值不能换算成模型出图速度。

```bash
nvcc -O3 -arch=sm_89 scripts/probe.cu -lcublas -o cache/probe
cache/probe >results/qkv.csv
```

## 第一轮

```bash
source .venv/bin/activate
bash scripts/run.sh --split dev
bash scripts/run.sh --split test
bash scripts/finalize.sh pilot
```

## 第二轮

```bash
RUNNER=scripts.budget bash scripts/run.sh --config configs/budget.json --run runs/budget
bash scripts/finalize.sh budget
python -m scripts.check
python -m scripts.overview
```

若只想跑一个样例，使用下列命令。它在另一个输出目录下执行。正式评分默认要求样本齐全，临时检查可加 --partial。

```bash
GPUS=0 bash scripts/run.sh --cases dog --seeds 317 --arms base30 base4 early4 --run runs/smoke
HF_HUB_OFFLINE=1 python -m scripts.score --partial --run runs/smoke --out results/smoke
python -m scripts.gallery --run runs/smoke --out results/smoke
```

实验重启时自动跳过同配置已完成的 PNG/JSON 文件对。断点续跑时保持 GPUS 和卡序不变。若修改推理代码、图像清单或配置，应使用新的 --run 目录，防止结果混合。已有原始结果可以直接运行评分、核查和结果页脚本。GPU 服务器无需启动 Web 服务，本地浏览器打开 results/pilot/index.html 或 results/budget/index.html 即可。

## 输出说明

| 文件 | 用途 |
|---|---|
| runs/轮次/图片编号/种子/ | 原分辨率控制图、生成图和每次前向的轨迹统计 |
| results/轮次/index.html 和 thumbs/ | 离线对照页及 384 像素缩略图 |
| rows.csv、per_image.csv | 每次生成及按照片聚合的明细 |
| summary.csv、contrasts.csv | 组均值、计时分位数和配对重采样区间 |
| traces.json | 运行哈希、σ、权重、各次更新范数、相邻方向余弦与汇总指标 |
| results/repeat.csv | 两轮重复条件的一致性检查 |
| results/sensitivity.csv、sensitivity_rows.csv | 原始控制图固定，改变评测阈值或容差后的结果 |
| logs/ | 各 GPU 的运行日志与评分记录，仅远端保留 |

配置中的种子锁定初始噪声，控制图后验的全局种子为 100000 加同一数值。repeat.csv 用图像 RGB 字节摘要比较两轮重跑，跨环境和不同硬件不保证完全相同。

若要另做独占延迟复测，可在空闲 GPU 使用下列命令。脚本固定开发样本 dog 与种子 317，预热后轮换 6 个配置，记录每次调用前后的计算进程数。额外负载存在时退出，防止把共享测量误标成独占结果。该脚本独立于两轮实验，已有表格保留了当时的全部延迟。

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 HF_HOME="$PWD/cache/hf" python -m scripts.latency
```
