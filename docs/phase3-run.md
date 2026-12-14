# 第三阶段复现指南

> 这是分阶段的实验记录。Git 副本请从[仓库运行指南](../README.md)开始。下文涉及整套历史封存清单、盲评包或原图的命令仅适用于对应完整归档。生成命令请在独立工作区运行。

在 flow-control 根目录执行，沿用[环境和权重](run.md)及[第二阶段](phase2-run.md)。服务器上的原始照片、文本特征、去噪轨迹和完整 PNG 各自保留在本项目目录。无需读取服务器中其他工程。

## 离线核查

本机使用已交付的小模型和计分记录，不需要 GPU 或 SD3 大模型。复算前先检查文件摘要，避免把重写后的文件当成原始记录。不要用 Python 的 -O 模式，以免关闭断言。

```bash
source .venv/bin/activate
shasum -a 256 -c results/phase3/files.sha256
python -m unittest discover -s tests
python -m phase3.check
python -m phase3.robustness
python -m phase3.gridcheck
python -m phase3.gridbench --check
python -m phase3.gridrefs_check
python -m phase3.gridblind verify
python -m phase3.gallery page
python -m phase3.gridpage
```

复算程序检查锁定协议、训练来源、推理代码和权重、测试输入与像素记录、实际计时调用数、独立与共享前缀的输出一致性。统计从各组 rows.csv 重算。前两批主检验、事后增加的对照分别保留。最后两条重建离线网页，gridpage 同时需要中文字体。离线检查核对原有哈希记录，重新解码每张无损图需要在保留 runs 文件夹的服务器重跑评分。绘图另用 `python -m phase3.probe_report` 和 `python -m phase3.figures`。默认字体为 macOS 华文黑体，其他环境可用环境变量 FLOW_CJK_FONT 指定中文字体路径。

## 单图运行

预先放好 models/base、models/control，保留 configs/phase2.json、configs/base.lock.json 和 results/phase3/train 下需要的权重及对应 JSON。加载本地模型，无需教师、训练轨迹或完整数据集。输入一张 RGB 照片，程序中心裁切后提取 Canny。命令中的路径是第二批清单的第一张图，演示时可以替换为本地已获授权的照片和匹配的提示词。每次用新的输出目录。

```bash
source .venv/bin/activate
source phase2/env.sh
CUDA_VISIBLE_DEVICES=0 python -m phase3.demo \
  --image data/phase3_grid/originals/000000454798.jpg \
  --prompt "there is a young boy that is riding a horse" \
  --seed 74123 --arm move_conv --out runs/phase3/my_grid_demo
```

输出 control.png、result.png、sample.json。已保存[此例的推理记录](../results/phase3/demo_grid/sample.json)与[输出](../results/phase3/demo_grid/result.png)。后者记录实际模型调用、种子、输入与输出哈希。使用 `--arm split` 作免训练对照，保持文件、提示词和种子相同。首次使用新提示词会先离线编码文本并缓存，结束后释放编码器。不要把模型加载和文本预处理的耗时混入报告中的生成阶段耗时。

## 从头运行

下列命令用于新的独立实验目录。不要覆盖本轮已完成的结果。沿用前两阶段的模型、冻结文件、原始图和标注缓存。probe 与 collect 的开发图检查依赖第二阶段 runs/phase2 和 runs/phase2-tail 的原始记录。若只用现有学生推理可略过这些步骤。四卡并行采用一张卡一个进程，单卡可在启动器前设 `GPUS=0`。

```bash
source .venv/bin/activate
source phase2/env.sh
python -m phase3.prepare
CUDA_VISIBLE_DEVICES=0 python -m phase3.data
bash phase3/launch.sh probe
bash phase3/launch.sh collect
python -m phase3.score --plan configs/phase3_dev.json
python -m phase3.aggregate --plan configs/phase3_dev.json
bash phase3/launch.sh train
bash phase3/launch.sh infer --plan configs/phase3_val.json
python -m phase3.score --plan configs/phase3_val.json
python -m phase3.aggregate --plan configs/phase3_val.json
```

训练脚本拒绝覆盖已有检查点。验证后封存协议和四份权重再进入独立测试。复用已交付的权重与元数据时须保留原锁文件。重新训练会产生不同的训练耗时等元数据，新实验须在单独副本中生成自己的锁和日志。锁只允许首次写入。

```bash
python - <<'PY'
from phase3.references import LOCK, identity, write_json
if LOCK.exists():
    raise FileExistsError("Preserve the original study lock")
write_json(LOCK,identity())
PY
bash phase3/launch.sh infer --plan configs/phase3_test.json
bash phase3/launch.sh references
python -m phase3.score --plan configs/phase3_all.json
python -m phase3.gallery previews
CUDA_VISIBLE_DEVICES=0 python -m phase3.bench --tag clean
python -m phase3.check
python -m phase3.gallery page
python -m phase3.figures
```

测试分两批生成。infer 每组独立创建带条件和噪声的 Block，仅在同一组内共享完全相同的前缀。references 另起管线生成 6、30 步全程控制。计分必须使用含全体九个方案的 phase3_all.json。测速若出现并发计算进程，保留未完成记录，用新的 `--tag` 在空闲卡重跑完整七轮，并在 `phase3.check` 指定对应的 `--bench` 标签。

## 第一批匿名人工评价（conv 对 split）

```bash
python -m phase3.blind build --plan configs/phase3_all.json
python -m phase3.blind summarize --key results/phase3/blind/key.json answers*.json
```

第二条只在有真实导出文件时使用。评审只需 public 子目录（重跑目录下的 `results/phase3/blind/public/index.html`），同级 key.json 由实验组织者保存。每张测试照片只抽一组种子，种子序号与卷积所在侧的四种组合各 8 对。建议先盲评再查看有标签的对照页。结构、文本和整体观感分别作答，允许平手与跳过。重复的匿名会话会被拒绝，多名评审对同一照片的投票不能当成独立图像样本。

## 开发集追加的等计算量干预

这组是在第三阶段测试完成后提出的探索性实验。仍然只使用前一阶段的 16 张开发图。依赖 collect 产生的 oracle PNG，以核对持有缓存和第 5 步四分两组像素，并复用已有 30 步参照。

```bash
bash phase3/launch.sh positions
python -m phase3.score --plan configs/phase3_positions.json
python -m phase3.aggregate --plan configs/phase3_positions.json
python -m phase3.robustness
```

最后一条从现有计分文件复算种子敏感性和位置干预统计，本地不需要原图或 GPU。测速与单图演示使用的验证样本不计入测试照片数量。

## 开发集上的求值位置调整

```bash
bash phase3/launch.sh relocate
python -m phase3.score --plan configs/phase3_relocate.json
python -m phase3.aggregate --plan configs/phase3_relocate.json
```

保持 sigma 数组与原调度器位于同一设备，防止改变浮点运算路径。首版调试中把 sigma 留在 CPU，hold 的像素一致性检查失败，四个进程在写入任何计分图前退出。修正后要求 16 张 hold 图都精确复现。[每组网格与实际调用记录](../results/phase3/relocate/trace/)保留在本地。

## 新照片上的网格确认

前提是原检查点及第一批锁文件已就位。新清单来自原 COCO 候选池的下一段，和所有旧照片按 RGB 去重。第二次测试的模型、原始评分程序和统计程序与第一批完全一致，只替换样本与种子接口。若复现已交付的研究，直接用其 grid 锁。只有在新副本里创建独立研究时，才在生成前执行一次 `python -m phase3.gridtest lock`。

```bash
python -m phase3.newdata
CUDA_VISIBLE_DEVICES=0 python - <<'PY'
from phase2.intervene import encode
from phase3.gridtest import jobs
encode([(c,s,c["prompt"]) for c,s in list(jobs("test",2))[::2]])
PY
bash phase3/launch.sh gridtest generate
python -m phase3.gridtest score
python -m phase3.gridtest aggregate
python -m phase3.gridcheck
python -m phase3.gridpage
```

最后两条也可用本地计分和图片复算结果并绘图。单图推理命令支持 `--arm move` 或 `--arm move_conv`。组合方案在新时间网格的末步使用原检查点，不需要重新拟合。

## 组合方案的补充计时和同图对照

这些检查在第二批主检验锁定并完成后追加。使用锁定组的首个输入，先做独占单卡计时。与质量评测分开，7 轮内每轮重新打乱 4 种方案的运行顺序。默认结果目录为 `results/phase3/bench/grid`，已有记录时程序会拒绝覆盖。重跑用新的 `--tag`，并在离线核查时传入同一标签。下方为新副本首次执行的顺序。

```bash
CUDA_VISIBLE_DEVICES=2 python -m phase3.gridbench
python -m phase3.gridbench --check
bash phase3/launch.sh gridrefs generate
CUDA_VISIBLE_DEVICES='' python -m phase3.gridrefs score
python -m phase3.gridrefs_check
python -m phase3.gridpage
```

补充对照独立存放在 [grid_refs](../results/phase3/grid_refs/)，沿用第二批 64 组输入，新增 128 张 full 和 hold。把 move、move_conv 的原始输出复制到新目录，仍以四图批次计分并检查重测误差。两次计分的重复图片只入表一次。[主检验拼图](../results/phase3/grid/sheets/)与补充对照拼图（重跑目录下的 `results/phase3/grid_refs/sheets/`）在同一离线页（重跑目录下的 `results/phase3/grid/index.html`）查看。对照程序会把测速中的 full 输出与计分图逐像素比对。若在独立副本中重跑改用了新计时标签，需把通过独占检查的那次结果作为该副本中的 `bench/grid` 记录保留。

## 第二批匿名人工评价（move_conv 对 split）

```bash
python -m phase3.gridblind build
python -m phase3.gridblind verify
python -m phase3.gridblind summarize answers*.json
```

已构建时从第二条开始。汇总命令只适用于实际评审的导出文件。只向评审提供 grid_blind/public（重跑目录下的 `results/phase3/grid_blind/public/index.html`） 整个子目录，保留同级的 key.json，分开收集两项实验的结果。第二批每张照片确定性抽取一个种子，左右顺序与种子序号的四种组合各 8 对，检查了 64 张生成图的 RGB 摘要和 96 张展示图。尚未录入任何真实评审意见。

## 交付检查

在独立副本中完成两批报告、图表、两份单图演示、计时和两组盲评材料后，用 `python -m phase3.seal` 生成该副本的文件摘要。此操作会重写清单，复核已有交付物时直接使用文首校验命令。清单覆盖第三阶段代码、数据索引、小模型、计分记录、预览、文档与测试。服务器独立目录中的原始大模型和全尺寸批量生成图不包含在本地清单中。

本次 macOS 与服务器 Linux 的复算中，oracle、val、test、grid 和 grid_refs 的 `paired.csv` 有部分 bootstrap 区间端点出现浮点末位差异。逐列比对的最大绝对差为 1.39×10⁻¹⁷，均差、胜负数和原始计分一致。两端交付清单使用同一版本，保留 Linux 复算副本。若在不同平台重算，先核验原始文件摘要，再以数值容差检查重算区间。
