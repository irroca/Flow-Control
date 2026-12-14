# 2026 年 12 月 14 日复现记录

按原来的样本、种子和实验协议重新采集教师数据，独立拟合四个修正器，并以冻结权重重跑四阶段生成、评分、消融和计时。复现沿用原有样本，不增加独立测试集大小。

| 检查 | 结果 |
|---|---|
| [输入和缓存](checks/inputs.json) | 652 张原照、1,304 份裁剪、40 个模型文件、663 份文本特征、320 份评分缓存 |
| [早期](checks/early.json)及[后期](checks/late.json)核查 | 6,860 个计分位置的 RGB 摘要一致，去重为 6,540 幅。第四阶段 1,700 份 PNG 和 JSON 同时满足原文件摘要 |
| [独立拟合](retrain/comparison.json)与[本地核查](checks/refit-local.json) | 四份权重的 SHA-256、最佳步、损失曲线均一致。训练时长与部分显存记录不同 |
| [严格表格比较](checks/results.json)和[平台复算](checks/platform/comparison.json) | 8 份 CSV 和 1 份 JSON 的末位差异在原 Mac 环境复算时消失。第四阶段逐图表及判定完全一致 |
| [盲评包](checks/blind-comparison.json) | 三套材料共 96 对，294 个文件匹配。没有真人评分 |

[新计时记录](results/benchmark.json)中，[同图五轮](results/phase4/latency/p0/summary.csv)和[五图各一轮](results/phase4/latency/panel/summary.csv)的组合中位耗时为 2.486、2.557 秒，相对 30 步全控制分别加速 7.00 和 7.06 倍。计时范围为采样与解码。原报告记录了不同温度条件下的历史测速。

16 份开发轨迹缺少历史字节摘要，只能核对元数据与张量结构。48 个训练提示词的特征摘要及 22 个换色提示词的 pooled 摘要仅能与复现记录交叉核对。这里保留核验收据，重新生成原生证据请从[仓库运行指南](../../README.md)开始。
