# 六步可控生成中的时间网格与局部速度修正

给定一张 Canny 边缘图和英文提示词，在 **6 次 DiT、2 次 ControlNet 前向**的预算内，如何让生成图兼顾轮廓与文本语义？本项目使用 SD3.5 Medium、TensorArt Canny ControlNet 和 FlowMatch Euler，将末端极短一步的求值移到首段中点，再用一个 87,808 参数的卷积网络近似末段平均速度。

[研究报告](PROJECT_REPORT.md) · [PDF](output/pdf/flow-control-report.pdf) · [实验协议](docs/phase4-protocol.md) · [逐图评分](results/phase4/rows.csv) · [复现记录](reproduction/20261214/README.md)

![独立测试集上组合方法相对同预算基线的配对差值与区间](results/phase4/figures/forest.png)

| 200 张独立照片，每张两个种子 | 末段平分 split | 仅移位 move | 移位加卷积 move_conv | 组合相对 split 的差值与 95% 区间 |
|---|---:|---:|---:|---:|
| 512 校正边缘 F1 | 0.08551 | 0.10571 | 0.12279 | +0.03727 [0.03137, 0.04347] |
| SigLIP 图文余弦 | 0.08209 | 0.10202 | 0.10243 | +0.02034 [0.01690, 0.02393] |

[最终判定](results/phase4/decision.json)按照片配对统计。双种子平均有 145/200 张两项同升，两个种子分别都同升的有 77/200 张。新一轮 L40 复测中，组合相对 30 步全控制的采样加解码加速约 7 倍，与 split 耗时接近。在 50 张长步参照子集上，两项均分仍低于 30 步。尚无真人偏好结论。

克隆后从本地浏览器打开 [results/phase4/index.html](results/phase4/index.html) 可以浏览全部 400 组对照。GitHub 文件页只显示 HTML 源文件。

## 1. 不下载模型，核验现有结果

以下命令从克隆目录运行。第一条仅需 Python 3.11 或更新版本的标准库，核对冻结配置、四份自训练权重、历史表格和第四阶段的评分、轨迹与拼图。第二组用 NumPy 从原始评分表重新计算 96 组统计对照，无需 GPU。

```bash
python3 -B -m scripts.check_repo
```

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6
python -B -m phase4.crosscheck
```

这两项检查使用仓库中的参考结果，不会重新生成图片。要核验新生成的 RGB 像素，见第 4 节。

## 2. 下载公开输入并建立独立实验目录

在 Linux GPU 主机上克隆仓库并进入仓库根目录。原实验使用 Python 3.12、PyTorch 2.7.1 + CUDA 12.6、4 张 L40 48 GB。准备 Bash、curl、flock、cmp、nvidia-smi 与可用的 NVIDIA 驱动。建议为工作区预留 60 GB 以上空间。预检要求每张选用的卡至少有 32,000 MiB 空闲显存。

```bash
python3.12 scripts/prepare_workspace.py ../flow-replay --plan
python3.12 scripts/prepare_workspace.py ../flow-replay --workers 5
```

第二条命令从 Git 副本复制代码、冻结配置、四个小型修正器和预检记录，在相邻目录下载并核验 693 个外部文件。原始仓库不会被写入实验结果。

| 外部输入 | 来源与固定依据 |
|---|---|
| 12 张首轮 PNG | [逐图地址和哈希](data/cases.json)，优先访问 GitHub 原始文件，失败时使用 GitHub API |
| 640 张 COCO val2017 照片和 1 个压缩标注片段 | [第二阶段](data/phase2/cases.json)、[训练与第一批测试](data/phase3/cases.json)、[第二批测试](data/phase3_grid/cases.json)、[最终测试](data/phase4/cases.json)，从 COCO S3 读取 |
| 40 个模型文件，共 22.02 GB | ModelScope 上的 [SD3.5 Medium](configs/base.lock.json)、[Canny ControlNet](configs/control.lock.json)、[SigLIP](configs/siglip.lock.json)。先用锁定版本，再尝试默认分支，只接受相同的 SHA-256 |

下载中断后用原命令继续。已正确完成的文件会复验并跳过。若源文件变化，脚本拒绝用不同内容替代。可用 `--group data` 或 `--group models` 分批下载，最后用默认的 `--group all` 完成准备。已有包含 `data/` 和 `models/` 的副本时，可在首次准备时使用 `--local /path/to/assets --offline`，仅从本地复制。工作区准备完成后直接进入下一步。

进入工作区准备 Python 环境。若在新的终端继续，每次先进入对应目录并激活环境。

```bash
cd ../flow-replay
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip check
python -B -m unittest discover -s tests
```

## 3. 单图演示或完整重跑

在工作区运行单图推理。输入为最终测试集的第一张照片和第一个种子。可把方法换成 `split` 或 `move`，同时指定另一个空输出路径。

```bash
source phase2/env.sh
CUDA_VISIBLE_DEVICES=0 python -m phase3.demo \
  --image data/phase4/originals/000000134722.jpg \
  --prompt "Fast commuter train moving past an outdoor platform." \
  --seed 110721 --arm move_conv --out runs/demo-001
```

完整复现实验同样从工作区运行。单卡时把 `GPUS=0,1,2,3` 改为 `GPUS=0`。测速使用单独空闲的 GPU，监控需要驱动支持查询时钟事件。

```bash
GPUS=0,1,2,3 bash archive_tools/replay.sh &&
bash archive_tools/supplements.sh &&
GPU=0 bash archive_tools/benchmark.sh
```

- [主流程](archive_tools/replay.sh)核验输入，预编码文本，运行四阶段生成和评分，重新采集教师轨迹并独立拟合修正器。冻结生成读 `results/phase3/train/`，独立重训写 `retrain/`，权重和损失比较见 `retrain/comparison.json`。
- [补充实验](archive_tools/supplements.sh)生成盲评材料、开发集统计和探针结果。[测速](archive_tools/benchmark.sh)输出 `results/benchmark.json`。原生图和逐图记录在 `runs/`，各步骤日志和完成标记在 `logs/rebuild/`。
- 完整复现严格核对预热像素与实验锁。更换硬件、驱动或算子可能触发差异而停止。检查失败步骤的日志后在相同工作区重试。修改实验配置或代码时请另建工作区，避免沿用旧的完成标记。

## 4. 比较新结果和仓库参考值

回到 Git 克隆目录，保持工作区的 Python 环境激活。以下命令假定工作区与 Git 仓库同级，目录名为 `flow-replay`。

```bash
work=../flow-replay
out=$(mktemp -d)
echo "$out"
python -B archive_tools/verify_early.py --original . --replay "$work" --stage all --out "$out/early.json"
python -B archive_tools/verify_late.py --original . --replay "$work" --stage all --out "$out/late.json"
python -B archive_tools/compare_results.py --replay "$work" --out "$out/tables.json"
```

前两条验证脚本读取原生图片、元数据及教师轨迹。最后一个脚本严格比较 116 个 CSV 和 16 个关键 JSON。退出码 0 表示稳定字段一致，1 表示存在差异，2 表示记录不完整或格式异常。请检查实际差异。上次 Linux 复现有 8 份 CSV 和 1 份 JSON 存在跨平台浮点末位差异，详见[复算记录](reproduction/20261214/checks/platform/comparison.json)。

## 仓库范围

仓库保留源代码、数据清单、模型锁、项目自训练权重、历史评分与审计依据、最终拼图、研究报告和复现核查摘要。公开模型、数据原图、原尺寸生成图、缓存、虚拟环境、盲评分组密钥和服务器日志均不提交。完整历史清单还引用了未分发文件，供脚本核对历史摘要。直接在 Git 副本运行 `phase4.archive` 或校验整个历史清单会因缺少这些文件失败。请使用本页命令。

数据来源与使用条件见[首轮数据说明](data/README.md)、[COCO 子集说明](data/phase2/README.md)与[模型来源](docs/research.md)。如果公开发布，需核对随附报告、样图和对照拼图中涉及的原图署名与再分发条件。
