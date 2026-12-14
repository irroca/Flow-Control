# 首轮控制实验的 12 张输入图

`cases.json` 为固定清单，包含原图、英文提示词、来源、许可、分组和 SHA-256。图片均为 CC0，原始 PNG 未改写。提示词依据中心正方形裁剪手工撰写。原图只用于计算控制条件，提示词描述与原图相符的内容。此集合不能用于测量文本与控制冲突时的优先级。

- 8 张来自 [GB82 Image Dataset](https://github.com/gianni-rosato/gb82-image-set/tree/502f9f94cb73d1ad5c89ce06fe6b100d0a27df8f)，均为 576 × 576。
- 4 张来自 [scikit-image 0.25.2](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/_fetchers.py)，包含 `coffee`、`chelsea`、`brick` 和 `gravel`。后两张是灰度纹理图，加载时应转换为 RGB。

开发集 4 张，测试集 8 张。集合很小，且密集纹理和稀疏边缘均有覆盖。建议对照边缘密度及逐图表现解读结果，保留所有样本。多随机种子不会增加独立原图数。高于原图分辨率的评测会受到上采样影响。

从项目根目录执行 `python3 data/verify.py` 可离线核验内容。添加 `--fetch` 会从固定版本补齐缺失文件，已有文件不会覆盖。
