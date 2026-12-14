# COCO Captions 2017 验证集子集

本目录保留 [320 图锁定清单](cases.json) 和 [前 16 图开发清单](dev.json)。图像来自 COCO 2017 validation，文本来自 COCO Captions 的 captions_val2017.json。按标注中的 CC BY 2.0 图像标记筛选。文本归属 COCO 标注贡献者，标注采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。原图作者各自保留权利，清单列出原始链接及元数据许可证。参考 [COCO 使用条款](https://cocodataset.org/dataset/termsofuse.htm)。外发前需逐一确认原作者署名等条件。

在项目根目录执行 `python -m phase2.prepare` 下载图片，重建清单时核验哈希。原始图片仅用于内部实验。输入处理包括居中裁切、上采样、灰度化和提取边缘，原始描述可能包含裁掉的主体。额外换色实验的派生提示词保留在独立结果表中。
