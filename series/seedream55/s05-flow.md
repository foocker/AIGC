---
id: S05
title: 流匹配、条件目标与采样方向
kind: 数学推导与参数化约定
source_ids: ["sd30", "qwen-image", "qwen-layered", "diffusers-qwen"]
---

# 流匹配、条件目标与采样方向

图文主干到底该输出什么，才能从噪声走到目标图？先把路径、标签和积分方向统一起来，许多看起来像实现细节的符号错误就能提前排除。

## 一条明确的训练路径

设干净目标 latent 为 $z_0$，独立高斯噪声为 $\epsilon$。本系列统一取 $\sigma=0$ 为数据端，$\sigma=1$ 为噪声端：

$$
z_\sigma=(1-\sigma)z_0+\sigma\epsilon,\qquad
u^*=\frac{\mathrm dz_\sigma}{\mathrm d\sigma}=\epsilon-z_0.
$$

条件 $c$ 包括指令、干净源图与参考。网络 $u_\theta(z_\sigma,\sigma,c)$ 在平方误差下学习速度：

$$
\mathcal L=\mathbb E\left[
w(\sigma)\|u_\theta(z_\sigma,\sigma,c)-(\epsilon-z_0)\|^2
\right].
$$

固定当前位置 $z,\sigma,c$ 时，令 $U=\epsilon-z_0$。平方误差可分解成

$$
\mathbb E[\|u-U\|^2\mid z,\sigma,c]
=\|u-\mathbb E[U\mid z,\sigma,c]\|^2
+\mathbb E[\|U-\mathbb E[U\mid z,\sigma,c]\|^2\mid z,\sigma,c].
$$

所以最优网络预测的是条件均值，它不会自动知道训练时抽到的那一对 $z_0,\epsilon$。样本插值路径是直线，不代表边缘速度场的所有生成轨迹也是直线。

## 从速度走回数据

Euler 更新写为

$$
z_{\sigma_{k+1}}=z_{\sigma_k}
+(\sigma_{k+1}-\sigma_k)u_\theta(z_{\sigma_k},\sigma_k,c),
\quad \sigma_{k+1}<\sigma_k.
$$

当预测恰好为常量 $\epsilon-z_0$ 时，从 $z_1=\epsilon$ 一步积分到0会得到 $z_0$。这是用来检查符号的算术，不是对实际网络一步无损生成的证明。

同一路径还给出

$$
\hat z_0=z_\sigma-\sigma u_\theta,\qquad
\hat\epsilon=z_\sigma+(1-\sigma)u_\theta.
$$

若 pipeline 返回的是 $\hat z_0$，就不能再把它当速度直接乘步长。源码中 Transformer 输出、guidance、scheduler 和 step 函数必须沿同一套参数化逐个核对。

## 论文的时间方向可能相反

Qwen-Image-Layered 论文使用 $x_t=t x_0+(1-t)x_1$，其中 $x_1$ 为噪声。它的 $t$ 从0走向1，标签为 $x_0-x_1$。取 $t=1-\sigma$ 就能对应本章，但速度也要变号：

$$
\frac{\mathrm dx}{\mathrm d\sigma}
=-\frac{\mathrm dx}{\mathrm dt}.
$$

两种约定都成立；把论文的正向标签配上代码的反向步长才会出错。透明与 RGB 两种 codec 也要各自遵循配套的 latent 归一化。

## 条件不参加哪项损失

编辑中源图是已知条件，不应因为与目标拼成一条序列，就给所有源 token 加噪并计算生成损失。设 $W_{bi}$ 标记样本 $b$ 的有效目标标量，则

$$
\ell_b=\frac{\sum_i W_{bi}(u_{\theta,bi}-u^*_{bi})^2}
{\sum_i W_{bi}}.
$$

先按每个样本的有效元素归一，再对有效样本平均。零有效目标的样本应跳过或拒绝，不能用分母加一个小数把它伪装成低损失。padding、源条件和真实静态区域又是不同概念，掩码要按任务分别定义。
