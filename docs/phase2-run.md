# 第二阶段复现与核验

> 这是分阶段的实验记录。Git 副本请从[仓库运行指南](../README.md)开始。下文涉及整套历史封存清单、盲评包或原图的命令仅适用于对应完整归档。生成命令请在独立工作区运行。

从项目根目录执行。远端沿用本项目独立目录中的 Python 3.12 虚拟环境和已经校验的三套模型。新环境先按[初始安装](run.md)恢复权重、首轮数据和依赖。所有命令只写本目录的子目录。若 GPU 有别的负载，选择显存足够的卡。单卡时把下方的 `GPUS=0,1,2,3` 改成 `GPUS=0`。

## 数据与评测校准

```bash
source .venv/bin/activate
source phase2/env.sh
python -m phase2.prepare
python -m phase2.design
python -m unittest discover -s tests
python -m phase2.audit
python -m phase2.calibrate
python -m phase2.detail --calibrate
```

[样本清单](../data/phase2/cases.json)锁定 COCO 2017 val 的图像编号、最小非空标注编号、输入字节和尺寸加 RGB 摘要。原图和压缩标注缓存不纳入版本管理。下载中断可恢复，脚本遇到损坏或不可用样本会报错。原 COCO 图像元数据的许可证 4 为 CC BY 2.0。英文描述来源于 COCO Captions 标注，标注许可为 CC BY 4.0。遵循 [COCO 使用条款](https://cocodataset.org/dataset/termsofuse.htm)。清单含 Flickr 链接，未逐一补全作者信息，对外发布前请核实各图来源、署名和衍生物分发要求。项目没有打包模型。

## 主实验

```bash
CUDA_VISIBLE_DEVICES=0 python -m phase2.encode
GPUS=0,1,2,3 bash phase2/launch.sh
python -m phase2.score --fresh
bash phase2/complete.sh
python -m phase2.check_gallery
```

可先加 `--split dev` 运行 16 张开发图。默认运行包含开发集和测试集的全量 320 张。每个进程在开始时用同图同种子比对原生管线的 full 和 front，两组都要求 RGB 像素完全一致。生成器按清单序号分卡，每张图内部按种子打乱九个方案，按 PNG 和 JSON 文件对恢复。改变数据、生成实现、模型锁文件或协议时不要混用旧目录。GPU 时钟或其他任务可能影响用时。

如果希望评分与生成重叠，可在另一终端激活相同环境运行 `python -m phase2.score --watch`。CPU 端只处理所有策略均写完的样本，20 分钟没有新的完整样本时退出，可重启。已有缓存以原始记录和代码哈希索引。`--fresh` 可跳过评分缓存。正式汇总前 `phase2.seal` 再逐个检查图像像素、源记录、评分缓存和关联的文件哈希。在已同步完整统计的本地项目可直接用 `python -m phase2.analyze` 从已封存轨迹重新生成表格。仅生成完开发样本且已在评分缓存中时，运行 `python -m phase2.analyze --dev`，该模式不会输出主假设判定。

### 计算量怎么读

预先缓存三个文本编码器的结果，同一图像只采样一次条件后验与初始噪声。每个策略从相同状态开始，完整执行六次调度器更新。只有控制历史完整相同、当前 latent 逐元素一致时才允许直接复用这一图的既有模型预测。hold 的陈旧残差是单一方案内部的近似，需要与跨方案精确前缀复用区分。hold 使用单独的前缀键。开发集上的诊断强制重算全程轨迹，每一步额外关闭控制求一个速度，额外速度从未用于生成更新。

- n_dit、n_control 描述单独部署一次所需的主干与控制网络调用，均包括合批的两条 CFG 分支。weights 记录控制网络刷新位置和倍率，applied 记录残差实际参与各步的倍率。
- computed_dit、computed_control 记录本次实验执行的新增调用，diagnostic_dit 单列机制探测。rows.csv 的 seconds 只计新增求值、求解与解码，不可用于方案间测速。
- 独立测速清除方案之间的共享缓存，按随机顺序轮换 7 轮。每轮固定同一张开发图，统计从已准备好的噪声、文本与控制 latent 到生成 PIL 图的时间。只用 CPU 前后计时且 CUDA 同步，包含解码、不含文本编码、控制图编码、磁盘保存或评分。无额外进程时可直接运行下列前两条命令。共享环境下在 clock 命令后加 `--shared`，保留每次测量前后的进程数并另存。时延表拒绝不完整的七轮记录。check_input 会加载完整管线，需另选显存充足的卡。

```bash
CUDA_VISIBLE_DEVICES=0 python -m phase2.clock
python -m phase2.timing_report
CUDA_VISIBLE_DEVICES=0 python -m phase2.check_input
```

### 补充实验

```bash
GPUS=0,1,2,3 bash phase2/color_run.sh
python -m phase2.colors
GPUS=0,1,2,3 bash phase2/tail_run.sh
python -m phase2.tail_score
GPUS=0,1,2,3 bash phase2/factorial_run.sh
python -m phase2.factor_score
python -m phase2.diagnostics
```

补充换色脚本保留原句其他字符及大小写。开发集网格实验直接替换第六个模型求值节点，避免逆变换再前移带来的前五个节点浮点差异。tail/contrasts.csv 内的差值为调整网格后减默认，带 minus_off 的行再扣除无控制方案同一指标的改变量。完整试验顺序与判据见[设计](phase2-protocol.md)。

分段缓存实验依赖默认网格与末段网格的 full、hold 原始结果。它在独立的单进程推理循环中临时替换控制日程函数，退出后恢复。每次清空精确预计算缓存。分段对照使用 16 张开发图，两个网格各追加 early、late 两个配置，均为 6 次主干、4 次控制、6 次注入。见[分段方案](phase2-cache.md)。factor_score 在 CPU 上重评 128 个单元，把已有 64 个结果和 tail 表比对。diagnostics 再从本地表生成联合改善计数及相对 30 步的配对区间。

check_gallery 需在能访问原图的服务器运行。它重新编码全部 3,200 张缩略图，逐字节验证，再保存有序摘要。改变 Pillow 或 JPEG 库时编码结果可能不同。clock 为防止误覆盖使用独占创建模式。已有 timing.csv 时可直接运行 timing_report 重算。仅在准备独立重测时另存旧的原始计时及汇总文件。

## 本地结果与展示

将远端 results/phase2 完整拷回同级目录后可在本地执行以下命令。图表默认调用 macOS 系统中文字体，其他平台可设环境变量 FLOW_CJK_FONT 指向可用的中文 TrueType 字体文件。检查脚本会核验全部缩略图，重算主区间与 294 个全测试集配对均差，检查颜色和网格试验与主试验的同名样本，再写入 files.sha256。

```bash
python -m phase2.analyze
python -m phase2.factor_score --analyze-only
python -m phase2.diagnostics
python -m phase2.figures
python -m phase2.recheck
shasum -a 256 -c results/phase2/files.sha256
```

对照页面 `results/phase2/index.html` 直接离线打开，和同级 thumbs 目录共同使用。默认左侧是等积分的末两步，右侧是前两步，表中差值为右减左。若要复查高频伪影，需在远端查看 runs/phase2 下对应的 1024 PNG。原尺寸图像不随缩略页分发。

本地统计可在不加载权重的环境运行，依赖 Python、NumPy 和 Pillow。运行完整单元测试还需要项目其余依赖。若只是检查已交付文件，直接运行最后一行，Linux 也可用 `sha256sum -c results/phase2/files.sha256`。先核对原始结果再重新生成图表，重生成可能因不同平台的浮点或字体渲染改变摘要。recheck 会重写结果校验清单。校验清单用于发现文件缺失与改动，无法证明外部来源或冻结的时间。

主试验输出位于 `runs/phase2`，其他三批依次位于 `runs/phase2-color`、`runs/phase2-tail`、`runs/phase2-factorial`。每个样本目录按 ID、种子两级组织。原始 PNG 只保留在本项目的服务器目录。开发图尾段干预与分段缓存的汇总分别在 [tail](../results/phase2/tail/summary.csv) 和 [factorial](../results/phase2/factorial/summary.csv)。[全部检查](../results/phase2/checks.json) 包含独立核验的表行数与区间数。
