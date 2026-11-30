---
id: S02
title: 图像VAE：压缩、细字与RGBA表示
kind: 基础方法与公开替代规格
source_ids: ["sd30", "sd40", "qwen-image", "qwen-layered", "diffusers-qwen"]
---

# 图像VAE：压缩、细字与RGBA表示

图像进入扩散主干前，通常先压成 latent。压缩省下计算，也决定了小字、发丝和透明边缘还能剩下多少信息。后面主干再大，也找不回编码阶段已经丢掉的像素。

## 从像素到主干token

设输入为 $x\in\mathbb R^{B\times C_x\times H\times W}$，空间压缩率为 $r$，latent 通道为 $C_z$。VAE 输出的空间网格为 $H/r,W/r$；若主干再按每轴 $p$ 个 latent 位置拼成 patch，则

$$
N=\frac{HW}{r^2p^2},\qquad d_{\mathrm{in}}=C_zp^2.
$$

这两个式子分别算序列长度与每个 token 的内容维度，都与 Transformer 隐藏宽度 $d$ 不是一回事。

以 Qwen-Image 原系列公开规格为例：$r=8,C_z=16,p=2$，每个 token 因此有64维输入，等效覆盖16像素的空间步长；1024方图得到4096个 token。这里说的是网格步长，VAE 的真实感受野通常更大，并不是每个 token 只管一块互不重叠的16像素方块。

Seedream 4.0 报告说明它采用更高压缩率的 VAE 以减少 token，但没有给出本系列可以直接套用的5.5精确配置。预算里的8与16都明确属于 Qwen 替代实例。

## VAE目标与重建上限

一种对角高斯后验写成

$$
q_\phi(z\mid x)=\mathcal N(\mu_\phi(x),
\operatorname{diag}(\sigma_\phi^2(x))),\qquad
z=\mu_\phi+\sigma_\phi\odot\epsilon.
$$

高斯先验下的 KL 为

$$
D_{\mathrm{KL}}=\frac12\sum_j
\left(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1\right).
$$

实际 codec 还可能用上像素、感知与对抗目标。是否取后验均值、是否采样、latent 如何减均值与缩放，都要服从具体权重接口。单凭网络类叫 AutoencoderKL，判断不出每次编辑是否重新随机采样后验。

Qwen-Image 报告里"冻结共享 encoder、微调图像 decoder"是改善小字重建的一条具体路线。它说明 codec 端可以影响最终文字质量，但不等于只改 decoder 就能解决所有长文字生成。

## RGB与RGBA不是保存格式的差别

RGB 输入可以补全不透明 alpha，写成 $(x,1)$；透明前景则含独立的颜色和覆盖信息。Qwen-Image-Layered 的公开方法把 encoder 首层与 decoder 末层从三通道扩展到四通道，并用混合 RGB/RGBA 数据训练共同潜空间。

这种扩展可以复制旧 RGB 权重、对新增输入通道零初始化，以保留一部分初始行为。但初始 alpha、latent 分布、归一化与解码精度仍然要训练——这不是给输出 PNG 多写一列数就能换来的能力。

## 先做哪种重建检查

分别用干净输入测小字、表格线、发丝、玻璃与烟雾。比较 $x$ 与 $D(E(x))$，报告字形错误、边缘泄漏，以及在黑白背景上的合成误差。真实输入只过一次 codec 就明显变色，百轮编辑的漂移就不能全算到采样器头上。

多轮系统还应同时保留原始工作图与已接受版本：原像素是硬保持的依据，压缩 latent 是生成计算的依据。两者承担不同任务，不必强求同一种表示既无损又高度压缩。
