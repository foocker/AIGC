# 13｜并行解码蒸馏：Qwen-Image-2.1-Fun-Acc

对象：[Hugging Face](https://huggingface.co/alibaba-pai/Qwen-Image-2.1-Fun-Acc-LoRAs)、[ModelScope](https://modelscope.cn/models/PAI/Qwen-Image-2.1-Fun-Acc-LoRAs)。发布方为 Alibaba PAI，使用 Parallel Decoding Distillation（PDD）做少步文生图和编辑。

## 为何单列这个案例

它同样追求少步生成，但不能当成任意 Euler 四步 LoRA 的替换文件。PDD 有配套执行逻辑，模型卡给出 `qwenimage21_pdd.py`、`lora_utils_pdd.py` 和专门的预测脚本。产品集成成本应包含执行器，而不仅是权重下载。

## 已确认的发布信息

文件为 `models/Qwen-Image-2.1-Fun-Acc-4Step.safetensors`，**rank 64、alpha 64、BF16、4 NFE**。仓库提供文生图、图像编辑及 VideoX-Fun 接入示例；[VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun) 是相关运行框架。

NFE 是函数评估次数，不自动等于四步对应四次相同成本的串行前向，也不等于端到端十倍加速。判断性能应跟踪具体实现、批处理与显存。

模型卡未完整披露该 checkpoint 的训练样本清单、数据规模和完整训练曲线。论文/方法公开与这个权重可完全复训仍有距离。

## 对比图证明的范围

页面并列教师 40 NFE、本方案 4 NFE、Viggle v0.1 4 NFE。它并非和 Viggle v0.3 六步、官方 Turbo 等全部当前版本的统一评测，不能用该图得出最新产品排行。

作者列出的退化包括密集小字笔画扭曲、编辑结果略模糊或偏暗。对于带价格、配料表、尺码表的商品图，这些退化可能比审美差异更重要。

## 集成与验收

先用仓库自带预测脚本跑固定输入，验证实现和权重配套；再迁移服务。将模型、执行器代码版本、PDD 参数打包发布，避免只更新 LoRA 而让旧执行器继续运行。

拟定三组测试：无字摄影 20 条、精确中英文本 20 条、局部编辑 20 条。OCR 分别计算整串准确率与字符准确率，编辑记录主体颜色和保留区域。性能报告须给相同卡型、batch、尺寸、预热状态，以及失败重试后的单张可接受结果成本。

## 产品判断

适合作为快速预览或低文字密度素材候选；文本密集交付是否可用，应由测试结果决定。若应用只愿维护标准 Diffusers 接口，必须先估算引入 PDD 实现的维护成本；算法层节省的时间，可能被运维复杂度抵消。

来源：[模型卡快照](sources/model-cards/alibaba-pai__Qwen-Image-2.1-Fun-Acc-LoRAs.md)。
