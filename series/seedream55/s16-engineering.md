---
id: S16
title: 公开工程路线与最小机制代码
kind: 固定源码阅读，未运行模型
source_ids: ["qwen-image", "qwen-layered", "qwen-code", "layered-code", "diffusers-qwen"]
---

# 公开工程路线与最小机制代码

这一篇把候选机制落到真实代码上。目标是让读者找到三件事：输入怎么编码、目标怎么采样、输出怎么合成。把几个仓库名称连起来，称不上复现了 Seedream。

## 三条路线分别承担任务

| 路线 | 公开入口 | 使用边界 |
|---|---|---|
| RGB编辑基线 | [QwenImageEditPipeline](https://github.com/huggingface/diffusers/blob/08d5de30ed6ccde08f27ef2884e9c4c971cc3bbb/src/diffusers/pipelines/qwenimage/pipeline_qwenimage_edit.py) | 原系列单图编辑与双编码阅读 |
| 多图条件基线 | [QwenImageEditPlusPipeline](https://github.com/huggingface/diffusers/blob/08d5de30ed6ccde08f27ef2884e9c4c971cc3bbb/src/diffusers/pipelines/qwenimage/pipeline_qwenimage_edit_plus.py) | 按对应Edit版本与模型配置使用，不能只替换类名复用所有旧参数 |
| 图像分层 | [QwenImageLayeredPipeline](https://github.com/huggingface/diffusers/blob/08d5de30ed6ccde08f27ef2884e9c4c971cc3bbb/src/diffusers/pipelines/qwenimage/pipeline_qwenimage_layered.py) | 发布权重偏重输入图到多RGBA分解，通用透明文生图另需训练验证 |

代码主对照固定为 Diffusers commit 08d5de30ed6ccde08f27ef2884e9c4c971cc3bbb。Qwen 官方仓库与 Layered 官方仓库的固定 revision 记录在来源登记中。实际权重、许可证、依赖与硬件按各项目自行匹配；本版没有下载权重，也没有运行这些 pipeline。

## 按调用链阅读

在固定源码的 qwenimage pipeline 目录里，先找 encode_prompt、prepare_latents、_pack_latents、Transformer 调用、scheduler.step 和解码。它们分别回答语义条件、源 latent、patch 布局、预测目标与输出这几层的协议。

在 [transformer_qwenimage.py](https://github.com/huggingface/diffusers/blob/08d5de30ed6ccde08f27ef2884e9c4c971cc3bbb/src/diffusers/models/transformers/transformer_qwenimage.py) 中，QwenDoubleStreamAttnProcessor2_0 对图像与文字分别投影，再做联合注意力；QwenImageTransformerBlock 返回更新后的文字和图像状态。参数名虽然叫 encoder_hidden_states，也不能据此推断它始终只读。

RGBA 路线另读 Layered pipeline、[VAE实现](https://github.com/huggingface/diffusers/blob/08d5de30ed6ccde08f27ef2884e9c4c971cc3bbb/src/diffusers/models/autoencoders/autoencoder_kl_qwenimage.py)及权重配置。同一个 Python 类可以由不同配置构造，构造器的默认值不等于某份 checkpoint 的真实通道数。真正实施时，模型配置、文件头和 state_dict 形状还要交叉核验。

## 机制一：保护区直接复制

下面是本文自行编写的数组机制，输入图都已处在相同尺寸、相同颜色工作表示。alpha=0 的地方直接复制，省掉无谓往返；alpha>0 包括软边缘，属于允许混合的区域。

~~~python
import numpy as np

def protected_composite(source, generated, alpha):
    # source/generated: H,W,C floating point work images.
    # alpha: H,W,1 in [0,1]; coordinates already aligned.
    out = source.copy()
    active = alpha[..., 0] > 0
    a = alpha[active]
    out[active] = (a * generated[active]
                   + (1 - a) * source[active])
    return out
~~~

它只定义交付合成，不负责区域定位、跨色彩转换或消除不自然的接缝。写成 JPEG 再读回来，也不会保留数组级的严格等值。

## 机制二：预乘RGBA叠加

~~~python
def over_premultiplied(front_p, front_a, back_p, back_a):
    # All arrays are linear-light; RGB is premultiplied once.
    out_p = front_p + (1 - front_a) * back_p
    out_a = front_a + (1 - front_a) * back_a
    return out_p, out_a
~~~

这里 back 也可以是半透明层。输入若是直通道 RGB，应先各自乘上 alpha；输出需要直通道时，只在 out_a>0 处做除法，完全透明处按约定填值。

## 机制三：有效目标的样本均值

~~~python
def sample_mean_mse(pred, target, valid):
    # Arrays: B,N,C; valid: B,N,1 or B,N,C.
    w = np.broadcast_to(valid, pred.shape).astype(np.float64)
    den = w.sum(axis=(1, 2))
    eligible = den > 0
    if not eligible.any():
        raise ValueError("No supervised target in this batch")
    num = ((pred - target) ** 2 * w).sum(axis=(1, 2))
    return np.mean(num[eligible] / den[eligible])
~~~

这段只演示归一化的含义，不是训练实现。实际训练要在框架里保留梯度、用 FP32 计算损失，并处理分布式的全局有效计数。

## 沿一条请求记录张量，而不是只读类名

从一张输入图开始，先记录原始尺寸、规范化后的工作图和两条条件路径的实际输入。接着记录语义序列长度、源图潜变量形状、分块后词元数、目标词元数及图像位置列表。每一步同时记录配置身份与数据类型，形状才能对应到真实调用，而不只是一份示意图。

在主干入口，检查图像序列由哪些部分拼成、哪一段属于待更新目标；在输出处，检查是否只取回目标预测，再传给调度器。源与目标都在同一数组里，不意味着调度器应更新整个数组。解码前再核对解包尺寸和潜变量反归一化，避免把布局错误留给VAE“自动修复”。

首轮源码阅读可形成这样一份候选记录：

| 位置 | 至少记录什么 | 能排除什么误解 |
|---|---|---|
| 条件预处理 | 缩放、裁切、模板与有效长度 | 同一文件必然是同一坐标网格 |
| 潜变量准备 | 后验取值、均值标准差、源与目标布局 | 形状相同即可任意换VAE |
| 主干调用 | 总词元数、位置、时间与引导输入 | 拼接条件都应参与采样更新 |
| 调度器更新 | 输出参数化、目标切片与步长 | 任意预测都可以直接乘步长 |
| 导出与验收 | 解码、合成、色彩与文件回读 | 数组正确就保证交付文件正确 |

## 最小机制怎样验证才有意义

保护合成的有效检查是：零alpha区与源数组严格相等，满alpha区取生成值，中间alpha按公式混合，并且最终文件回读仍满足预定标准。仅用一张看起来没变化的预览，无法排除区域索引、通道广播或导出问题。

预乘合成可检查透明层是否为恒等操作、不透明前景是否覆盖背景，再用半透明前后景验证顺序与alpha。损失归一化则检查无效位置改变是否影响结果、不同有效长度的样本是否符合预定权重。这样的例子验证实际数学性质，比照抄函数内部每一行更有价值。

这些机制检查通过后，才接完整模型任务。若新增条件模块未被保存，进程内生成可能正常，重启后却回到原基座；因此还要比较保存前后同一固定请求的配置与输出行为。恢复验证属于模型工程的一部分，不能等正式训练结束才补做。

## 实施时先证明什么

原版生成与重建、条件替换、保护区复制、alpha 合成和中断恢复，各自建立基线。单元机制正确，不证明模型能力成立；没运行模型，也不能报告 GPU 通过率。新增模块必须进入优化器、保存与推理加载，不能只是前向图里的一个名字。

## 源码机制四：潜变量怎样可逆地分块

固定`QwenImageEditPipeline._pack_latents`的核心代码为：

~~~python
latents = latents.view(
    batch_size, num_channels_latents,
    height // 2, 2, width // 2, 2)
latents = latents.permute(0, 2, 4, 1, 3, 5)
latents = latents.reshape(
    batch_size, (height // 2) * (width // 2),
    num_channels_latents * 4)
~~~

这里的`height`与`width`是潜变量网格尺寸。输入形状为 $[B,16,128,128]$，先拆出每轴块内的2个位置，再重排为 $[B,64,64,16,2,2]$，最后展平为 $[B,4096,64]$。

代码没有取平均或丢弃元素，逆操作可以逐元素恢复。教学`pack2/unpack2`用NumPy实现同样的数组顺序，并检验全部数值往返相等。

## 源码机制五：条件拼接后为什么只更新目标

固定编辑流程在每步将当前目标放在前面、干净源词元放在后面，调用真实Transformer接口，再切回目标段。下列为同一分支的节选，省略了回调与无条件引导分支：

~~~python
latent_model_input = torch.cat(
    [latents, image_latents], dim=1)
noise_pred = self.transformer(
    hidden_states=latent_model_input,
    timestep=timestep / 1000,
    guidance=guidance,
    encoder_hidden_states_mask=prompt_embeds_mask,
    encoder_hidden_states=prompt_embeds,
    img_shapes=img_shapes,
    attention_kwargs=self.attention_kwargs,
    return_dict=False,
)[0]
noise_pred = noise_pred[:, :latents.size(1)]
latents = self.scheduler.step(
    noise_pred, t, latents, return_dict=False)[0]
~~~

变量名`noise_pred`不独立决定其数学参数化，要连同配套调度器理解。它的形状是目标预测段，源词元用于条件读取而不交给这一步调度器更新。源码中的时间除以1000属于该实现协议，不意味着任何自定义训练的时间变量都应该额外再除一次。

## 从数据样本到模型输出，完整追踪一次

以数据章SEED-Data-Edit街道加人物样例为例，原始数据加载器读取源图、指令和目标；公开图示未提供的掩码保留缺失。接入基座时按配套处理器准备VLM条件，VAE分别编码源和训练目标。训练构造带噪目标并计算有效速度损失；推理没有目标图，从噪声开始，仅复用源、指令和允许参考。

采样完成后按公开逆分块、通道反归一化和解码得到候选，再映射回记录中的工作画布，用`replace`执行最终合成。记录候选、模型与条件版本、文字检查和保持误差；通过之后写入已接受状态。这条链明确了数据、模型与交付各自负责什么，关键代码才有具体上下文。

本书随附代码只检查NumPy数组机制，没有安装或运行完整模型。PyTorch训练步是接口示例，上游节选是固定源码阅读；实际图像来自注明出处的公开论文，不能把数组检查或论文展示写成本文的模型训练与推理结果。

## 本章要点

- 固定源码、配置与权重身份后，按预处理、条件编码、潜变量打包、主干、调度器和解码顺序阅读，避免仅凭类名判断行为。
- 张量记录同时包含形状、位置、数值协议和条件来源，源目标拼接之后尤其要核对更新切片。
- 保护合成、预乘叠加与损失均值可分别验证数学性质，数组机制正确仍要经过文件回读和实际模型验收。
- 新模块需要同时进入前向、优化器、保存和加载，进程内能运行不足以证明恢复后的系统一致。
- 调用链明确后，下一章沿同样的张量与求值次数计算资源，把主干、编码、缓存和交付成本分开核算。
