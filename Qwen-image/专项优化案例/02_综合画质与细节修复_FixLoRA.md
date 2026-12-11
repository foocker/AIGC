# 02｜综合画质与细节修复：Fix LoRA

对象：[Fix](https://huggingface.co/e-n-v-y/Qwen-Image-2.1-Fix)、[Fix-v2.0](https://huggingface.co/e-n-v-y/Qwen-Image-2.1-Fix-v2.0)、[Opinionated-v1.0](https://huggingface.co/e-n-v-y/Qwen-Image-2.1-Fix-Opinionated-v1.0)。结论：可作为画质实验候选，现有材料不足以认定它“修复了大多数缺陷”。

## 问题与目标

用户说“AI 感重”，可能实际指色彩发灰、画面有噪点、细节模糊、构图不自然，也可能仅仅是不喜欢当前审美。先把反馈拆成可标注缺陷，否则训练目标会被“更好看”吞没。

Fix 初版宣称配合正确设置改善生成问题，并提示下载 workflow。其比较组是“无 LoRA 的原设置”对“LoRA 加推荐设置”。Opinionated 则明确写到“修复噪声，同时稍微改变构图”。

## 公开发布了什么

| 仓库 | 实际权重名 | 资料边界 |
|---|---|---|
| Fix | `qwen-image-2.1-fix-1.0-comfy.safetensors` | 有比较图和工作流提示 |
| Fix-v2.0 | `qwen2.1-detail-fix-2.0.safetensors` | 页面正文标题却为 Fix-v2.90，命名不一致 |
| Opinionated-v1.0 | `qwen2.1-detail-fix-opinionated-v1.0.safetensors` | 明示可能改变构图 |

本次查看的模型卡没有提供可核验的数据量、rank、完整训练配方和标准评测。因此不能根据名字编写“专门修复手部”“采用偏好学习”等训练故事。文件和版本应按实际下载项锁定，不按页面标题猜测。

## 现有证据能说明什么

有原图/处理图和交互比较页，能帮助观察作者选择的例子；不能分离设置变化与 LoRA 的独立贡献，也无法估算失败率。泛化到人物、商品文字、儿童插画仍需测试。

建议做四组对照：原参数无 LoRA、推荐参数无 LoRA、原参数加 LoRA、推荐参数加 LoRA。四组使用同样的输入、提示词和种子；再看画质是否提升、构图是否偏移。若收益只来自设置，应优先修正默认参数。

## 产品化案例设计

假设运营需要批量修复 200 张活动配图。先拿 40 张标注图建立问题集合：低对比、颗粒、细节不足、构图问题各 10 张。每张记录文字准确性、主体位置、局部纹理与盲选结果，不仅问“哪个更精美”。

对于已有构图审批的海报，位置漂移是阻断项；对于自由创作草图，可容忍一定构图变化。把相同 LoRA 用在这两种任务上，验收标准应不同。

## 是否值得复现训练

更适合作为评测与故障归因案例，暂不作为训练配方复现案例。若要自己训练，应先建立“同主体、同构图、质量缺陷不同”的配对数据，避免把噪声修复与风格迁移混成一个不可解释目标。这是拟议方案，不是该作者已披露的方法。

来源：[初版](sources/model-cards/e-n-v-y__Qwen-Image-2.1-Fix.md)、[v2 快照](sources/model-cards/e-n-v-y__Qwen-Image-2.1-Fix-v2.0.md)、[Opinionated 快照](sources/model-cards/e-n-v-y__Qwen-Image-2.1-Fix-Opinionated-v1.0.md)。
