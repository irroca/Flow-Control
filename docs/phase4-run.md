# P0 扩大验证的复现与审计

> 这是分阶段的实验记录。Git 副本请从[仓库运行指南](../README.md)开始。下文涉及整套历史封存清单、盲评包或原图的命令仅适用于对应完整归档。生成命令请在独立工作区运行。

[总报告](../PROJECT_REPORT.md)　[冻结协议](phase4-protocol.md)　[补充检查](phase4-supplement.md)　[实验对照页](../results/phase4/index.html)

在已恢复输入的独立实验目录运行。原生输出写入 `runs/phase4`。自动统计不需要大模型权重，复查原始像素需要 runs，重新出图需要 GPU。使用普通 Python 模式以保留所有断言。

## 1　核验交付记录

先查摘要，再复算。Linux 可将 `shasum -a 256 -c` 换为 `sha256sum -c`。本地只有缩略图时，audit 核验每个生成记录、评分缓存、图片摘要和 CSV 的关联。服务器另用 --pixels 逐一解码 1,700 张 1024 PNG 和核对元数据。

```bash
source .venv/bin/activate
shasum -a 256 -c results/phase4/files.sha256
python -B -m unittest discover -s tests
python -m phase4.audit
python -m phase4.latency --tag p0 --check
python -m phase4.latency_panel --tag panel --check
python -m phase4.blind verify
```

以下操作在临时目录复算原始汇总，不改封存数据。脚本检查两张均值表、96 个有方向的成对比较、整图双提升计数、两种子反向计数和相对 30 步的分差比。跨平台复算的配对区间出现浮点末位差异，最大绝对差约 4.17 × 10⁻¹⁷，低于复核容限 2 × 10⁻¹²。保留服务器原始汇总。详见 [差异记录](../results/phase4/crosscheck.json)。

```bash
python -m phase4.crosscheck
```

详细来源见 [判定](../results/phase4/decision.json)、[独立统计复核](../results/phase4/sensitivity.json)、[原始像素核验](../results/phase4/audit-remote.json) 和 [本地核验](../results/phase4/audit-local.json)。后两份收据仅 verified_raw_png 字段不同。原始像素的 SHA-256 记录 RGB 字节，png 字段另记压缩文件摘要。聚合摘要是在清单顺序下计算的。

## 2　只跑一张图

同一条命令把 --arm 替换为 split、move 或 move_conv，分别使用新的输出路径。演示采用本批第一张图和第一组种子。输入由照片取边，修正器看不到原照片 RGB。代码还会检查调用次数。执行需已有 [底座、控制模型与环境](run.md) 及 [训练好的修正器](../results/phase3/train/conv.safetensors) 和同名 JSON。

```bash
source .venv/bin/activate
source phase2/env.sh
CUDA_VISIBLE_DEVICES=0 python -m phase3.demo \
  --image data/phase4/originals/000000134722.jpg \
  --prompt "Fast commuter train moving past an outdoor platform." \
  --seed 110721 --arm move_conv --out runs/phase4-demo-001
```

对照初始噪声、控制 latent、文本、pooled 特征和结果。以下逐像素检查适用于同版本模型和运行栈。其他硬件或软件版本若不一致应单独说明。

```bash
python - <<'PY'
import json
from pathlib import Path
r = json.loads(Path("runs/phase4-demo-001/sample.json").read_bytes())
t = json.loads(Path("results/phase4/trace/coco000000134722_110721.json").read_bytes())
for k in ("noise_hash","condition_hash","text_hash","pooled_hash"):
    assert r[k] == t[k]
assert r["image_hash"] == t["arms"][r["arm"]]["rgb"]
PY
```

## 3　全量重跑

使用独立工作目录。依照 [第三阶段步骤](phase3-run.md) 准备此前所有清单、原图和权重。保留已交付的旧阶段锁、conv 权重及元数据、原先独立运行的 results/phase3/grid/trace，以及本轮冻结文件。新实验目录的 runs/phase4、results/phase4 的 trace、scores、sheets、latency 应为空。自动预检从上一批读取旧图记录核对新共享路径，独立于 P0 的计分样本。这里的重跑以相同权重和配置为前提。重训将产生新的权重或训练元数据，必须另建实验身份记录。

```bash
source .venv/bin/activate
source phase2/env.sh
python -m phase4.prepare
python -m phase4.verify_models
CUDA_VISIBLE_DEVICES=0 python -m phase2.encode
CUDA_VISIBLE_DEVICES=0 python -m phase4.design
bash phase4/launch.sh
CUDA_VISIBLE_DEVICES='' python -m phase4.score
python -m phase4.stats
python -m phase4.audit --pixels --workers 8
CUDA_VISIBLE_DEVICES='' python -m phase4.rescore
python -m phase4.recheck
python -m phase4.gallery
python -m phase4.blind build
python -m phase4.blind verify --pixels
```

实验通过 RANK 和 WORKERS 将长短任务分散到四卡。可以设置 `GPUS=0 bash phase4/launch.sh` 单卡串行跑。首次实验在另一个终端执行 `CUDA_VISIBLE_DEVICES='' python -m phase4.score --watch && python -m phase4.stats`，仅在 400 组齐全后写出总表。未完成时可用 `python -m phase4.audit --partial`。断点续跑会校验已存在的输出。正式锁生成命令 `python -m phase4.run lock` 仅供新的研究设计首次封存，原协议重跑直接沿用现有锁。

move 与 move_conv 共用完全相同的六次主干预测，在最后一次更新前分叉。每组由前向钩子核对实际调用数。补充复核用清单下标 0、1、64、65、128、129、196、197，两种子共 72 张输出。按单图批量重算 SigLIP，余弦归一化改用双精度，和原批量结果比较，允许绝对误差 0.000002。结构分数与频带指标也从原生 PNG 重算。点此查看 [评分抽查](../results/phase4/rescore.json)。

正式任务实际执行 10,200 次 DiT、7,000 次 ControlNet 和 400 次修正器。如每张输出都独立生成则对应 12,600、7,800 和 400 次。两种统计均不含预检、计时和演示。full30 质量评测使用原生 30 步管线，在第一次 ControlNet 输入处核对初始噪声和边缘 latent。

## 4　单卡生成延迟

等待并行任务结束，检查卡和温度，选一张空闲卡。两次独立测量均不复用方案间的轨迹。每次调用前后检查计算进程数，执行 CUDA 同步并记录峰值已分配显存。测速用准备好的输入张量执行 30 步全控制循环，每次均与质量测试的原生管线核验 RGB。封存目录中的标签不能重复写入。新实验可将以下命令第二个参数设为 `-repeat`，并在 --check 的标签后加同一后缀。

```bash
GPU=0 bash phase4/bench.sh p0
GPU=0 bash phase4/bench.sh panel
python -m phase4.latency --tag p0 --check
python -m phase4.latency_panel --tag panel --check
```

计时记录包括单图五轮及另外五张图各一轮，两份记录各 20 次。每一轮四方案顺序随机化，种子 3578。预热只作一致性检查。温度与时钟状态存在 logs/phase4/thermal_*.csv，每四秒一次，采样不能排除间隔中存在瞬时波动。本批的生成日志和计时状态可运行 python -m phase4.runtime 从原日志重算，脚本按本次时间戳筛选。汇总见 [运行记录](../results/phase4/runtime.json)。

## 5　检视结果及人工评价

[全量对照页](../results/phase4/index.html) 依赖同级 sheets 文件夹。选择主测试或 50 张子集，切换对照、筛选两项退化、查看两个种子。页面嵌入分数与照片顺序，缩略图仅供检视，计分用原生图。

匿名评审页面（重跑目录下的 `results/phase4/blind/public/index.html`） 与对照页用途不同。给评审者的包只保留 public/，不含 key.json 或任何分数。样本和随机分配见 [补充说明](phase4-supplement.md)。取得真实答卷后按下例汇总。统计保留平局、跳过和未答。一个会话标识只能提交一次，汇总本身无法核实作答者身份。不要将本报告中的人工查看个例当作盲评。

```bash
python -m phase4.blind summarize answers*.json
```

## 6　重绘图表和导出 PDF

绘图依赖 macOS 华文黑体或 FLOW_CJK_FONT 指定的中文字体。离线资料以根目录 PROJECT_REPORT.md 为准。Markdown 转换需要 markdown-it-py 3.0.0 和 fontTools 4.59.2，打印需要 Node.js、Playwright 和 Chrome。可将 CHROME 环境变量设为系统 Chrome 可执行文件的绝对路径。导出采用 A4，逐页校验文字是否越界和图片是否可解码。PDF 将项目相对链接显示成索引名，Markdown 中可点击相应链接。

```bash
python -m phase4.figures
uv pip install --target tmp/pdfs/build-deps markdown-it-py==3.0.0 fonttools==4.59.2
PYTHONPATH=tmp/pdfs/build-deps python -m phase4.publish
node phase4/print.cjs
```

原始图像、模型授权和来源记录分别见 [数据说明](../data/phase2/README.md)、[本批清单](../data/phase4/cases.json) 和 [模型与相关工作](research.md)。项目内拆分用于验证方法，未核查模型预训练集重合。再分发时需审查相关授权和摄影作者署名。

