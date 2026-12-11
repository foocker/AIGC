# 16｜线稿、姿态与局部重绘：ControlNet-Union

对象：[Hugging Face](https://huggingface.co/alibaba-pai/Qwen-Image-2.1-Fun-Controlnet-Union)、[ModelScope](https://modelscope.cn/models/PAI/Qwen-Image-2.1-Fun-Controlnet-Union)。这是约 **7.0GB 的控制分支权重，不是 LoRA**。将其单列，是因为它比普通风格 LoRA 更直接对应儿童线稿和结构控制。

## 用户需要的不只是风格

孩子画了一只三角耳朵、长尾巴的小动物，希望上色后仍保留其独特比例。设计师给出包装线框，希望画面遵循边界。演员姿态草图需要保住肢体方向。这些任务的核心是结构约束，单纯学某种插画风格不一定能做到。

## 公开结构

一套 checkpoint 支持 **Canny、Depth、Grayscale、HED、Lineart、MLSD、Pose、Scribble** 八种控制，同时支持 inpainting。控制分支包含 `control_img_in` 和 16 个 `control_blocks`，向主干的隔层位置注入控制信息，基座保持冻结。

输入组合包含控制潜变量、mask 和被遮挡图像潜变量。纯控制任务将不使用的通道补零；局部重绘时可以同时给 mask 和 pose/lineart，让区域内容既响应文本又遵循结构。以上来自模型卡实现说明，本文未独立审计全部训练代码。

## 接入条件

使用 `Qwen-Image-2.1-Fun-Controlnet-Union.safetensors`，配套 VideoX-Fun 配置 `config/qwenimage21/qwenimage21_control.yaml`。控制分支不包含基座，基座权重仍需单独准备。

页面示例为 **40 步、control_context_scale=1.0、seed 43**，CFG-distilled 推理设 guidance 1。mask 白色表示重绘、黑色表示保留。不要把图片上的涂鸦标记自动当成这个 mask，也不要把其他模型的 mask 语义套入。

## 效果和开放边界

发布了各类控制图及输出、inpainting 示例；没有足够的统一指标证明八种控制在所有输入上同样可靠。模型卡未披露完整训练数据清单与规模。七 GB 分支的载入、显存和并发代价也与小 LoRA 不同。

它能提供线稿约束，不等于能理解儿童画所有意图。轮廓不闭合、比例夸张、一个笔画代表多种含义，仍需要交互确认。

## 儿童绘画产品方案

拟议流程：展示原画 → 选择“保留线条上色”或“自由想象” → 用简短文字确认角色与颜色 → 生成候选 → 原画/结果叠层对比。原稿始终保留，模型输出不能被作为“纠正后的标准答案”。

将结构强度作为后台有限档位，验证是否造成僵硬照抄或脱离原画。首批 40 张授权原创线稿分别覆盖断线、粗细笔触、多物体、夸张比例；评价关键部位保留、颜色遵循、非选区变化，以及作者认为“还是我的画”的主观判断。该验证尚未实施。

## 训练决策

如果基础控制分支不能保留某类特征，先检查预处理是否抹掉笔画，再判断是否补充专门线稿数据。线条在边缘提取时已丢失，后续训练再大也未必能恢复作者意图。

来源：[模型卡快照](sources/model-cards/alibaba-pai__Qwen-Image-2.1-Fun-Controlnet-Union.md)。
