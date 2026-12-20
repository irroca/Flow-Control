# Flow-Control · 六步 Canny 可控生成

**用 6 次 DiT 和 2 次 ControlNet，在单张 L40 上用 2.59 秒完成 1024² 采样与解码。** 基于 SD3.5 Medium，将一次末端求值移到高噪声区，缓存控制残差，再沿学生自己的轨迹蒸馏 DiT LoRA。合并权重后用阻尼 AB2 更新，较 30+30 教师快 **6.99×**。在 COCO 的 200 张测试照片上，默认方案把 `split` 的 net_512 从 0.0855 提到 0.2082，PickScore 从 19.7222 提到 20.9009。复杂人像仍有交叉纹。

![客厅、床幔、码头、滨鸟与路牌的配对比较](results/refined/figures/fig1_hero_comparison.jpg)

每行固定照片、提示词和种子。青色线条表示源图 Canny，表头 FID 来自完整测试集。
可放大看第三行的桅杆、第四行的鸟腿和末行的路牌边缘。
另见[人像失败案例](results/refined/figures/fig5_limitations_portrait.jpg)与[完整技术报告](PROJECT_REPORT.md)。

## 核心结果

九个六步方案各生成 400 张图，每张源照片使用两个种子。
末行教师只在其中 50 张照片上生成 100 张图。跨行比较教师时请使用下面的配对子集。

| 方法 | 照片 | DiT+CN | net_512↑ | F1↑ | hf_share↓ | SigLIP↑ | CLIPScore↑ | PickScore↑ | DINO_src↑ | FID↓ | KID↓ | 秒↓ | 加速 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| split | 200 | 6+2 | 0.0855 | 0.2597 | 0.8012 | 0.0821 | 28.7331 | 19.7222 | 0.3597 | 180.92 | 0.025082 | 2.60 | 6.98× |
| full | 200 | 6+6 | 0.0697 | 0.2108 | 0.8005 | 0.0827 | 28.7942 | 19.8243 | 0.3480 | 181.48 | 0.024933 | 3.78 | 4.80× |
| move | 200 | 6+2 | 0.1057 | 0.3042 | 0.7471 | 0.1020 | 30.0770 | 20.3499 | 0.4152 | 159.97 | 0.014251 | 2.57 | 7.05× |
| move_conv | 200 | 6+2 | 0.1228 | 0.3356 | 0.7296 | 0.1024 | 30.1228 | 20.3635 | 0.4169 | 159.81 | 0.013733 | — | — |
| move_conv_retrain | 200 | 6+2 | 0.1268 | 0.3404 | 0.7238 | 0.1028 | 30.1212 | 20.3660 | 0.4177 | 159.30 | 0.013406 | 2.57 | 7.05× |
| move_ab2_damped | 200 | 6+2 | 0.1405 | 0.3542 | 0.6808 | 0.1034 | 30.0473 | 20.3524 | 0.4210 | 153.68 | 0.011690 | 2.59 | 7.00× |
| move_ab2_conv | 200 | 6+2 | 0.1511 | 0.3704 | 0.6703 | 0.1040 | 30.1399 | 20.3758 | 0.4233 | 153.94 | 0.011713 | 2.57 | 7.05× |
| move_lora | 200 | 6+2 | 0.1874 | 0.4304 | 0.6376 | 0.1169 | 30.6530 | 20.8427 | 0.4606 | 139.79 | 0.006168 | 2.60 | 6.97× |
| move_lora_ab2 | 200 | 6+2 | 0.2082 | 0.4540 | 0.5825 | 0.1184 | 30.6375 | 20.9009 | 0.4688 | 135.48 | 0.004990 | 2.59 | 6.99× |
| full30 | 50 | 30+30 | 0.1891 | 0.4285 | 0.6178 | 0.1186 | 30.6855 | 20.9130 | 0.4590 | — | — | 18.12 | 1.00× |

- **结构** · F1 以原分辨率匹配边缘。net_512 先缩图，再扣除错位后仍能获得的匹配分。
- **细节** · hf_share 是最细频带的能量占比。这里用于监测过多细纹，单独降低它也可能意味着模糊。
- **语义** · SigLIP、CLIPScore 衡量图文匹配，PickScore 是偏好模型评分，DINO_src 衡量与源图的特征相似度。
- **分布** · FID、未缩放 KID 使用 400 张生成图对 200 张源图。样本量和参考集不同的 FID 不能直接横比。
- **延迟** · 常驻 FP16 模型，输入已准备，按每组 20 次计时取中位数。加速比用未舍入中位数计算。横线表示缺少同口径测量。

[主表](results/refined/final_phase4_summary.csv) · [分布指标](results/refined/final_phase4_dist.json) · [L40 计时](results/refined/latency_summary.csv)

### 与教师同图比较

在 [ref30 配对子集](results/refined/final_phase4_ref_summary.csv) 上，默认方案的 net_512 为 0.2390，教师为 0.1891。
PickScore 则是 20.6563 对 20.9130，差值的 95% 区间为 [−0.37824, −0.13798]。
边缘更贴合输入，仍有感知质量差距。该子集参与过方案探索，不能算一次独立复验。

## 方法

![从网格与控制缓存，到轨迹蒸馏和合并部署](results/refined/figures/fig4_method_architecture.png)

1. **重新分配求值位置**。在 shift 后的 σ 坐标中，`move` 将首段二分。索引 0、4 计算 ControlNet，其他位置复用最近的残差。
2. **让学生在自己的状态上学习**。对前四步抽样重算速度，对最后两步联合反传。用 512 像素裁块约束感知、像素和梯度误差。
3. **部署时合并 LoRA**。第一步用 Euler，随后按相邻步长比修正速度。默认 α 为 0.25，无额外网络前向。

![左侧为配对延迟与偏好，右侧为全量九组指标](results/refined/figures/fig2_pareto_tradeoff.png)

固定 DiT 时，`move_ab2_conv` 的 net_512 达到 0.1511，PickScore 为 20.3758。
合并 LoRA 后，即使用 Euler，PickScore 也达到 20.8427。
继续加入阻尼 AB2，平均再增加 0.05818，按照片配对的 95% 区间为 [0.03833, 0.07793]。
CLIPScore 点估计略低于 Euler，差值区间覆盖零。

[配对统计](results/refined/final_phase4_paired.csv) · [控制与噪声诊断](results/refined/figures/fig3_mechanism_diagnostics.png)

## 快速开始

在仓库根目录执行。需要 Python 3.10 或更新版本，生成使用 CUDA。
基座、ControlNet、评测模型及 COCO 原图需单独准备。离线检查不加载大模型。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[sampling,eval]'
flow-control doctor
python -m flow_control --help
```

`doctor` 检查源码、项目文件、五个修正头、汇总表和适配器指纹。
无 CUDA 会显示 `cuda=false`，大权重缺失会显示 `adapter=skipped`。
已存在的文件校验失败会返回非零退出码。通过离线检查后仍需准备模型目录。

### 模型与权重

- 将兼容的 SD3.5 Medium Diffusers 目录放在 `models/base`，匹配的 Canny ControlNet 放在 `models/control`。
- [五个轻量头](results/refined/heads/)随仓库提供。大权重由 Git 忽略。
- 默认方案需要将 `adapter_model.safetensors` 放在[适配器配置](results/refined/adapters/move_lora/adapter_config.json)旁。
- [权重说明](results/refined/adapters/move_lora/README.md)记录了配置与权重的拼接顺序。

评测用 SHA-256 为 `0a52aaa024bf402f401d0ae61b322d7a3cb194dfc311114a54b42a989031306c`。
单独权重的 SHA-256 为 `90f78b18748adafeb9287a3ba20b3ad6c9950a84f18680eb08f255cf0afbfde7`。

### 命令行生成

将示例中的 `input.jpg` 替换为本地照片。程序居中裁剪后提取 Canny。

```bash
flow-control sample --image input.jpg --prompt "A shorebird on a sandy beach" \
  --out runs/bird.png --preset move_lora_ab2 --seed 110721 \
  --cfg-scale 4.5 --control-scale 0.8 --device cuda
```

没有 LoRA 权重时可直接运行 `move`。同一输入也能生成教师参照。

```bash
flow-control sample --image input.jpg --prompt "A shorebird on a sandy beach" \
  --preset move --out runs/move.png
flow-control sample --image input.jpg --prompt "A shorebird on a sandy beach" \
  --preset full30 --out runs/teacher.png
```

输出 JSON 包含路径、预设、实测调用数和耗时。CLI 耗时含输入准备，首次提示词编码可能较慢。
指定 `--adapter` 可加载其他本地 PEFT 目录，此时结果不再对应原表。

| 预设 | 求解与控制 | 附加权重 |
| --- | --- | --- |
| move_lora_ab2 | move，hold，AB2 α=0.25 | 合并 LoRA，默认 |
| move_lora | move，hold，Euler | 合并 LoRA |
| move_ab2_conv | AB2 α=0.5，末步仅用修正头 | 卷积头 |
| move_conv_retrain | move，hold，Euler | 同网格卷积头 |
| move_ab2_damped | move，hold，AB2 α=0.5 | 无 |
| move | move，hold，Euler | 无 |
| split | 二分尾段，hold，Euler | 无 |
| full | 默认六步，每步刷新 | 无 |
| full30 | 三十步 Euler，每步刷新 | 无 |

### Python SDK

```python
from flow_control.pipeline import FlowControlPipeline

pipe = FlowControlPipeline(
    device="cuda",
    adapter_path="results/refined/adapters/move_lora",
)
case = {"image": "input.jpg", "prompt": "A shorebird on a sandy beach"}
prepared = pipe.prepare(case, seed=110721)
image = pipe.sample(
    prepared, grid="move", policy="hold", solver="ab2",
    ab2_alpha=0.25, cfg_scale=4.5, control_scale=0.8,
)
assert pipe.last_counts == (6, 2)
image.save("bird.png")
```

在无适配器的新管线上调用 `sample_teacher30(prepared)` 可得到基座教师输出。
复用已合并的实例会保留 LoRA 对 DiT 的修改。

## 仓库导航

| 入口 | 内容 |
| --- | --- |
| [src/flow_control](src/flow_control/) | 管线、调度、修正头、蒸馏、指标、统计与 CLI |
| [scripts](scripts/) | 机制诊断、训练、评测、基准与绘图 |
| [results/refined](results/refined/) | 本轮原始分数、汇总、模型元数据与图片 |
| [tests](tests/) | CPU 模拟前向、预算、统计与历史回归 |
| [data/phase4/cases.json](data/phase4/cases.json) | 测试清单、提示词、照片来源与文件指纹 |

[phase2](phase2/)、[phase3](phase3/)、[phase4](phase4/) 与 [archive_tools](archive_tools/) 保留历史实验来源。
历史结果和锁文件用于回归核验。新开发从包接口开始。

## 复现与验证

以下命令在本地运行，不触发生成。

```bash
.venv/bin/python -B -m unittest discover -s tests
python3 -B -m scripts.check_repo
.venv/bin/python -B -m phase4.crosscheck
.venv/bin/flow-control doctor
```

重新绘制统计图需要 Matplotlib。照片拼图另需原始照片和远端实验目录中的逐图 PNG。

```bash
python -m pip install matplotlib
python -m scripts.plot_figures --plots
python -m scripts.plot_figures --photos
```

在具备完整历史输出、权重和离线缓存的 GPU 工作副本执行下列命令。
脚本检查物理 GPU 3，计时需要独占设备。运行会写入评测目录，请保留原始快照。

```bash
CUDA_VISIBLE_DEVICES=3 python -B -m scripts.eval_phase4_final
CUDA_VISIBLE_DEVICES=3 python -B -m scripts.benchmark_latency
```

训练过程、检查点选择、温控与误差区间见[技术报告](PROJECT_REPORT.md)。
