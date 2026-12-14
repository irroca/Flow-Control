# 为什么先研究采样与控制调用

## 底座选择

[SD3 的论文](https://arxiv.org/abs/2403.03206)描述了图像和文本使用不同权重、序列联合注意力的 MMDiT，以及偏向某些噪声水平训练的动机。具体权重采用 [Stability AI 的 SD3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium)，配 [TensorArt 第三方 Canny ControlNet](https://huggingface.co/tensorart/SD3.5M-Controlnet-Canny)。控制模型作者分别给出了原版 30 步与 Turbo 8 步的示例。这里仅用原版，避免同时改变权重、步数和 CFG。复现的是参数组合，输入换成了固定的 12 张公开图片。

选这个组合的原因是能现成复用强控制器，且实测 FP16 单卡可装下完整管线。项目初期直接测清楚退化，避免先训练一套未知水平的控制器。[SANA 的 HED 路线](https://github.com/NVlabs/Sana/blob/main/asset/docs/sana_controlnet.md)适合作为独立复验。换成 HED 会改变条件分布，不能直接横比当前 Canny 数值。[SANA-Sprint](https://openaccess.thecvf.com/content/ICCV2025/papers/Chen_SANA-Sprint_One-Step_Diffusion_with_Continuous-Time_Consistency_Distillation_ICCV_2025_paper.pdf) 已研究连续时间蒸馏与可控生成。单纯组合控制与少步生成不能视作首创。

## 数学约定

定义数据 latent 为 $x$，独立标准高斯为 $\epsilon$，取 $z_\sigma=(1-\sigma)x+\sigma\epsilon$。训练速度目标是 $\epsilon-x$。对固定条件 $c$，平方损失的最优解是条件期望 $v^*(z,\sigma,c)=\mathbb E[\epsilon-x\mid z_\sigma=z,c]$。采样从 $\sigma=1$ 走到 0，Euler 更新为

$$z_{i+1}=z_i+(\sigma_{i+1}-\sigma_i)v_\theta(z_i,\sigma_i,c).$$

若采用从噪声走向数据的正向时间 $t=1-\sigma$，对应速度整体反号。一条样本配对的插值路径是直线，边缘速度场的积分曲线仍可能弯曲。路径长度除以端点直线距离可供诊断，但近似直线也可能到达错误终点，不能用它代替生成质量。

采用 CFG 时，合成速度为 $v_-+w(v_+-v_-)$。这里负分支也有负提示词与空间条件，直接叫作完全无条件会误导。$w$ 控制正负文本分支的外推，ControlNet 强度则缩放控制残差，两者不能互换。少步时过度外推与较大的求解跨度可能共同导致失真，后续可以固定步数和条件测试 CFG。

## 一个可以精确验算的反例

令 $x\mid c\sim\mathcal N(\mu_c,\tau^2)$，记 $V=\sigma^2+(1-\sigma)^2\tau^2$。高斯条件期望给出

$$v^*=-\mu_c+\frac{\sigma-(1-\sigma)\tau^2}{V}(z_\sigma-(1-\sigma)\mu_c).$$

精确解为 $(1-\sigma)\mu_c+\sqrt{V}z_1$。Euler 更新仍能正确推进均值，标准差却会有偏差。用精确速度场在 CPU 上递推一份标准差，得到 [30 组结果](../results/gaussian.csv)。$\tau=1$ 时默认 4 步的终点标准差只有 0.5034，平分末段后为 0.6921，等距网格为 0.7200。$\tau=4$ 时等距网格比默认 4 步更差。这里的解析例子只说明数值离散会造成误差，图像端的结论必须依靠真实模型测量。

## 为什么移动最后一次求值

[Diffusers 0.36.0 调度器](https://github.com/huggingface/diffusers/blob/v0.36.0/src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py) 以 $s_k(u)=ku/[1+(k-1)u]$ 移动噪声节点。本底座 $k=3$。默认 4 步实测节点约为 $[1,0.85769,0.60215,0.00893,0]$。最后一次前向仅推进 0.00893，倒数第二次却推进 0.59322。把最后一次求值移到 0.30108 可拆分大步。显式传入 sigmas 时需要先应用逆变换 $s_{1/k}$，也不要重复传入末尾 0。[Align Your Steps](https://arxiv.org/abs/2404.14507) 已将时间网格作为推理优化对象，这里的单点移动是用来隔离变量的简易对照。

前强和后强两条曲线使用区间中点 $m_i$，取 $w_i=0.8[1\pm0.4(2m_i-1)]$。两者都满足 $\sum_i|\Delta\sigma_i|w_i=0.8$，但控制网络与主干是非线性的，实际影响不必相等。[SD3 ControlNet 源码](https://github.com/huggingface/diffusers/blob/v0.36.0/src/diffusers/pipelines/controlnet_sd3/pipeline_stable_diffusion_3_controlnet.py) 每步调用控制网络。因此需要真正跳过分支才能测量节省的算力。

## 何时值得训练

1. 先在更大的独立样本上确认哪些低步数失败仍无法由推理配置修复。按边缘密度和题材分层，引入更改颜色或材质的反事实提示词和小规模随机顺序盲评。当 F1 提升、视觉质量退化时，先分析阈值和细节丢失。
2. 若主要问题是结构丢失，优先冻住主干，比较轻量控制残差模块和现成控制器，保持采样器、初始化噪声、训练对数一致。若关闭控制后同样失真，先改求解或做速度场蒸馏。模型训练所用图片要另行核查授权并与测试集去重。
3. 若目标是 4 步质量，使用含步长条件的学生 $u(z,\sigma,h,c)$。从同一状态出发先取 $v_a=u_{teacher}(z,\sigma,h_a,c)$，再取 $v_b=u_{teacher}(z-h_av_a,\sigma-h_a,h_b,c)$。目标为 $\mathrm{stopgrad}[(h_av_a+h_bv_b)/(h_a+h_b)]$，监督跨度 $h_a+h_b$ 的学生。真实中间状态来自第一步预测，非等长步不能直接取算术平均。训练加入 $h\to0$ 的普通 FM 锚点，记录教师是否包含 CFG。若已把引导蒸入学生，推理切勿机械地再外推一次。参考 [Shortcut 论文](https://arxiv.org/abs/2410.12557) 与 [官方训练目标代码](https://github.com/kvfrans/shortcut-models/blob/main/targets_shortcut.py)。
4. 先做 512 张样本的过拟合及吞吐检查，再考虑扩充训练数据。按 16×128×128 的半精度图像 latent 和 333×4096 的半精度文本 token 估计，5 万对仅这两项约 151 GiB。若多缓存一份同尺寸条件 latent，另需约 24.4 GiB。还要留出原图、教师轨迹和检查点空间。数据缓存和训练尚未启动。

文本代理采用 [SigLIP B/16 224](https://huggingface.co/google/siglip-base-patch16-224)。模型由公开 ModelScope 仓库下载，以文件 SHA-256 锁定版本。底座和控制模型声明采用 Stability AI Community License，复现与分发前应阅读对应模型说明和许可。项目不打包权重。
