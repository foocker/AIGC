---
id: S16
title: 公开工程路线与最小机制代码
kind: 固定源码阅读，未运行模型
source_ids: ["qwen-image", "qwen-layered", "qwen-code", "layered-code", "diffusers-qwen"]
---

# 公开工程路线与最小机制代码

这一篇将候选机制对应到真实代码。目标是让读者找到输入怎样编码、目标怎样采样、输出怎样合成，而不是把几个仓库名称连起来就称为已经复现Seedream。

## 三条路线分别承担任务

| 路线 | 公开入口 | 使用边界 |
|---|---|---|
| RGB编辑基线 | [QwenImageEditPipeline](https://github.com/huggingface/diffusers/blob/08d5de30ed6ccde08f27ef2884e9c4c971cc3bbb/src/diffusers/pipelines/qwenimage/pipeline_qwenimage_edit.py) | 原系列单图编辑与双编码阅读 |
| 多图条件基线 | [QwenImageEditPlusPipeline](https://github.com/huggingface/diffusers/blob/08d5de30ed6ccde08f27ef2884e9c4c971cc3bbb/src/diffusers/pipelines/qwenimage/pipeline_qwenimage_edit_plus.py) | 按对应Edit版本与模型配置使用，不能只替换类名复用所有旧参数 |
| 图像分层 | [QwenImageLayeredPipeline](https://github.com/huggingface/diffusers/blob/08d5de30ed6ccde08f27ef2884e9c4c971cc3bbb/src/diffusers/pipelines/qwenimage/pipeline_qwenimage_layered.py) | 发布权重偏重输入图到多RGBA分解，通用透明文生图另需训练验证 |

代码主对照固定为 Diffusers commit 08d5de30ed6ccde08f27ef2884e9c4c971cc3bbb。Qwen官方仓库与Layered官方仓库的固定revision记录在来源登记中。实际权重、许可证、依赖与硬件应按各项目匹配；本版没有下载权重或运行这些pipeline。

## 按调用链阅读

在固定源码的 qwenimage pipeline目录中，先找 encode_prompt、prepare_latents、_pack_latents、Transformer调用、scheduler.step和解码。它们分别回答语义条件、源latent、patch布局、预测目标与输出的协议。

在 [transformer_qwenimage.py](https://github.com/huggingface/diffusers/blob/08d5de30ed6ccde08f27ef2884e9c4c971cc3bbb/src/diffusers/models/transformers/transformer_qwenimage.py) 中，QwenDoubleStreamAttnProcessor2_0 对图像与文字分别投影，再进行联合注意力；QwenImageTransformerBlock 返回更新后的文字和图像状态。虽然参数名使用 encoder_hidden_states，也不能据此推断它始终只读。

RGBA路线另读Layered pipeline和[VAE实现](https://github.com/huggingface/diffusers/blob/08d5de30ed6ccde08f27ef2884e9c4c971cc3bbb/src/diffusers/models/autoencoders/autoencoder_kl_qwenimage.py)及权重配置。相同Python类可以从不同配置构造，构造器默认值不等于某份checkpoint的真实通道数。模型配置、文件头和state_dict形状在真正实施时还要交叉核验。

## 机制一：保护区直接复制

下面是本文自行编写的数组机制，输入图都已在相同尺寸、颜色工作表示中。alpha=0的地方执行直接复制，避免无谓往返；alpha>0包括软边缘，属于允许混合的区域。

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

它只定义交付合成，不负责区域定位、跨色彩转换或消除不自然的接缝。写成JPEG再读取也不会保留数组级的严格等值。

## 机制二：预乘RGBA叠加

~~~python
def over_premultiplied(front_p, front_a, back_p, back_a):
    # All arrays are linear-light; RGB is premultiplied once.
    out_p = front_p + (1 - front_a) * back_p
    out_a = front_a + (1 - front_a) * back_a
    return out_p, out_a
~~~

这里back也可以是半透明层。若输入是直通道RGB，应先乘各自alpha；输出需要直通道时，仅在out_a>0处除法，完全透明处按约定填值。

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

这段只演示归一化含义，不是训练实现。实际训练应在框架中保留梯度、以FP32计算损失，并处理分布式全局有效计数。

## 实施时先证明什么

原版生成与重建、条件替换、保护区复制、alpha合成和中断恢复，分别建立基线。单元机制正确不证明模型能力成立；未运行模型也不能报告GPU通过率。新增模块必须进入优化器、保存与推理加载，不能只有前向图中的一个名字。
