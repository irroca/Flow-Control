# Flow-Control · 六步 Canny 可控生成

**用 6 次 DiT + 2 次 ControlNet，在单张 L40 上以 2.59 秒完成 1024² 生成与解码（较 30+30 教师快 6.99×）。**
基于 SD3.5 Medium，将末端冗余求值移至高噪声区并缓存控制残差，再沿学生自身轨迹蒸馏 rank-16 DiT LoRA（合并至 FP16，**零额外网络调用**），推理期叠加轻度阻尼 AB2（`α=0.25`）。在 200 张 COCO 测试图（400 张生成图/方案）上，`net_512` 从 `0.0855` 提至 **`0.2082`**，`PickScore` 从 `19.7222` 提至 **`20.9009`**，`FID` 从 `180.92` 降至 **`135.48`**。

![五类场景的配对视觉对比](results/refined/figures/fig1_hero_comparison.jpg)

完整分析与附录消融见 **[PROJECT_REPORT.md](PROJECT_REPORT.md)**；复杂人像局限性见 [fig5_limitations_portrait.jpg](results/refined/figures/fig5_limitations_portrait.jpg)。

## 方法流程

![Flow-Control 方法 Pipeline 流程图](results/refined/figures/fig4_method_architecture.png)

1. **`move` 网格 + `hold` 缓存**：移除 `σ=0.009→0` 冗余步，二分高噪声首段 `[1.0, 0.923]`，ControlNet 仅在索引 `0, 4` 计算并复用。
2. **轨迹对齐 DiT LoRA 蒸馏**：离线插值 192 张 `full30` 轨迹，结合在线前缀速度监督（`i=0..3`）、两步可微尾段 BPTT（`4→5→z₆`）和 `512²` 解码裁块 LPIPS/Sobel 损失，验证集选出 `ckpt_0144` 并合并至 FP16 DiT。
3. **阻尼 AB2 推理（`α=0.25`）**：复用上一步速度平滑离散误差，零额外前向，将 `hf_share` 从 `0.6376` 压至 `0.5825`。

## 核心结果（200 张 COCO 测试图 × 2 种子）

| 方法 | 预算 | `net_512`↑ | `F1`↑ | `hf_share`↓ | `SigLIP`↑ | `CLIPScore`↑ | `PickScore`↑ | `FID`↓ | `KID`↓ | L40 (s) | 加速 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `split`（原基线） | 6+2 | 0.0855 | 0.2597 | 0.8012 | 0.0821 | 28.7331 | 19.7222 | 180.92 | 0.025082 | 2.60 | 6.98× |
| `full` | 6+6 | 0.0697 | 0.2108 | 0.8005 | 0.0827 | 28.7942 | 19.8243 | 181.48 | 0.024933 | 3.78 | 4.80× |
| `move` | 6+2 | 0.1057 | 0.3042 | 0.7471 | 0.1020 | 30.0770 | 20.3499 | 159.97 | 0.014251 | 2.57 | 7.05× |
| `move_ab2_damped` | 6+2 | 0.1405 | 0.3542 | 0.6808 | 0.1034 | 30.0473 | 20.3524 | 153.68 | 0.011690 | 2.59 | 7.00× |
| `move_ab2_conv` | 6+2 | 0.1511 | 0.3704 | 0.6703 | 0.1040 | 30.1399 | 20.3758 | 153.94 | 0.011713 | 2.57 | 7.05× |
| `move_lora` | 6+2 | 0.1874 | 0.4304 | 0.6376 | 0.1169 | **30.6530** | 20.8427 | 139.79 | 0.006168 | 2.60 | 6.97× |
| **`move_lora_ab2`** | **6+2** | **0.2082** | **0.4540** | **0.5825** | **0.1184** | 30.6375 | **20.9009** | **135.48** | **0.004990** | **2.59** | **6.99×** |
| `full30`（50 图参考） | 30+30 | 0.1891 | 0.4285 | 0.6178 | 0.1186 | 30.6855 | 20.9130 | — | — | 18.12 | 1.00× |

![延迟与偏好 Pareto 对比](results/refined/figures/fig2_pareto_tradeoff.png)

## 快速开始

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[sampling,eval]'
flow-control doctor
```

将 SD3.5 Medium 置于 `models/base`、Canny ControlNet 置于 `models/control`，并按 [适配器说明](results/refined/adapters/move_lora/README.md) 放置 `adapter_model.safetensors` 后运行（默认预设即 `move_lora_ab2`）：

```bash
flow-control sample --image input.jpg --prompt "A shorebird on a sandy beach" \
  --out runs/bird.png --preset move_lora_ab2 --seed 110721
```

无 LoRA 权重时可切换 `--preset move`、`--preset move_ab2_conv` 或 `--preset full30`。Python SDK 用法见 `src/flow_control/pipeline.py`（`FlowControlPipeline`）。

## 仓库结构

```text
.
├── src/flow_control/          # 核心包：schedules / heads / distill / pipeline / metrics / stats / cli
├── scripts/                   # 训练、评测、计时基准、诊断与绘图脚本
├── tests/                     # 精简核心单元测试（35 项 CPU 单测）
├── configs/                   # base.lock.json / phase2.json / text_cache_encode.py
├── data/                      # 数据集清单（Zero-overlap 训练 / 验证 / 200 张测试）
├── results/refined/           # 主线汇总表、5 组轻量速度头、LoRA 元数据与 5 张配图
├── pyproject.toml             # 包依赖与 flow-control CLI 注册
├── PROJECT_REPORT.md          # 精简版技术报告（含附录 A–E 消融与诊断）
└── README.md
```

## 离线验证

```bash
.venv/bin/python -B -m unittest discover -s tests
.venv/bin/flow-control doctor
```
