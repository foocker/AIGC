# 12｜四步蒸馏与强化学习：LightX2V Lightning

对象：[Lightning](https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning)、[Lightning-v2-RL](https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning-v2-RL)，另核实 [ModelScope v2-RL](https://modelscope.cn/models/lightx2v/Qwen-Image-2.1-Lightning-v2-RL) 可访问。

## 产品问题与技术路线

目标是将文生图、单参考图编辑和多参考生成压到少步运行。初版是 DMD 蒸馏 LoRA；v2-RL 为蒸馏后强化学习改进的版本。蒸馏学习少步生成分布，RL 再以奖励信号优化结果，是两个阶段，不等同于普通风格 LoRA。

## 两个发布形态要分开

初版提供 `pytorch_lora_weights.safetensors`，模型卡称在 **16 张华为 Ascend 910B NPU** 上用 LightX2V 训练。四步示例使用 `sigmas=[1.0,0.75,0.5,0.25]`，CFG 1，并设置动态指数 shifting、`shift_terminal=None` 等参数。

v2-RL 模型卡则明确要求加载 **完整 Transformer**：`diffusion_pytorch_model.safetensors` 与 `config.json`，文本编码器、processor、VAE 仍来自原基座。文件存 FP32，可按示例用 BF16 加载；它不是包含所有组件的独立 pipeline 包。

本次文件列表还出现 `qwen_image_21_lightning_v2_rl_4steps_lora_rank64.safetensors`，但已读模型卡的主体说明及示例仍围绕完整 Transformer，未说明该新增适配器的底座依赖和等效性。不能据此直接教用户把它叠加到任意 2.1 基座。

## 调度与证据

v2-RL 必须读取仓库 `inference_config.json`。作者说明其四个 sigmas 已经偏移，不能再进行动态 shifting；Diffusers 不会自动读取这个自定义文件。这与初版、Viggle 的规则不同。

模型卡给出 4 步与基座 40 步的定性比较：CFG 1、相同增强提示词/参考图、1024²。图例覆盖文生图、单图编辑、多图生成，但不足以声称所有任务都更好或端到端快十倍。

## 训练数据开放到哪一步

LightX2V 公开训练及 RL 框架；RL 文档有 OpenGPT-4o-Image 适配器。仅凭“框架支持这个数据集”不能认定它就是该发布权重的实际完整训练语料，当前模型卡未给出完整数据与奖励配方。

同样，GitHub 上 `LightX2V_train_data_examples` 的几十条样例只是跑通流程用，不能写成 Lightning 的完整训练集。需要分别核对训练代码、发布配置、实际数据和 checkpoint 来源。

## 产品实验设计

拟议对照四组：基座、Lightning 初版、v2-RL 完整 Transformer、其他已验证加速 LoRA。每组固定 50 条同样任务，检查文字准确、编辑区域、参考身份与失败重试，再比较总成本。

若 RL 版本只是让画面更讨喜但误改商品 logo，应回到奖励设计：审美分不能代替编辑忠实度。这是待验证方向，本文没有取得其奖励消融实验，不能声称发现了实际奖励投机。

来源：[初版快照](sources/model-cards/lightx2v__Qwen-Image-2.1-Lightning.md)、[v2-RL 快照](sources/model-cards/lightx2v__Qwen-Image-2.1-Lightning-v2-RL.md)、[训练框架](https://github.com/ModelTC/LightX2V/tree/main/lightx2v_train)、[RL 框架](https://github.com/ModelTC/LightX2V/tree/main/lightx2v_rl)。
