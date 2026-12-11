# 09｜连续分镜生成：Next-Scene LoRA

对象：[akhaliq/Qwen-Image-2.1-Next-Scene-LoRA](https://huggingface.co/akhaliq/Qwen-Image-2.1-Next-Scene-LoRA)。输入当前画面和下一镜头指令，生成新的场景画面。它生成的是静态图，不是连续视频。

## 问题：要向前推进，也要保住同一个世界

普通图像编辑倾向于保留原构图。分镜需要拉远、转场、揭示环境、改变天气或人物动作，同时保持角色、场景和风格。只保住图像相似性会导致剧情不前进；只追求变化又会失去身份。

适合的首批场景是风景、建立镜头、环境变化。作者明确说静态肖像不是该版本的主要范围。

## 训练方案与数据

作者使用 **1,144 对**场景推进样本，来自 Blender 开放电影《Sintel》和《Tears of Steel》。Qwen3-VL-4B 为帧对写导演式描述，统一使用 `Next Scene:` 前缀，先写镜头变化，再写主体/照明变化。

训练基座为 Qwen-Image-2.1，AI-Toolkit `qwen_image_2`；**rank/alpha 64、AdamW8bit、lr 1e-4、512²、2,500 步**，使用量化基座训练。作者公开[原始帧对](https://huggingface.co/datasets/akhaliq/qwen21-next-scene-pairs-raw)与[带描述训练集](https://huggingface.co/datasets/akhaliq/qwen21-next-scene-train)。数据量不大，而且只来自两部电影，存在风格与内容偏置。

## 使用与权重格式

推荐 `next_scene_step2500.safetensors`，较温和版本为 step 1500；ComfyUI 起始强度 0.7—0.9。示例指令：

```text
Next Scene: The camera pulls back to a wide shot, revealing the small boat
beside the lighthouse. Keep the same traveler, coat and dusk lighting.
```

根目录权重已转换为 Diffusers 键布局；`checkpoints/` 下原始 AI-Toolkit 权重的 MLP 命名可能被 Diffusers 跳过。不能把加载成功当成所有参数都生效。

## 已知失败与修正证据

作者报告直接把输出连续回灌、强度 0.9 时，第 3—4 跳会放大颗粒并形成彩色噪点；示例缓解方案为 **强度 ≤0.7，每次输入做 0.5px 高斯模糊**。这是该仓库展示的经验，不是适用于所有视频/图像任务的通用规则。

页面提供了链式结果、不同检查点和基座比较图，但没有覆盖大量故事的统一身份保持率。末段镜头仍可能趋于保守，不能靠增加指令长度解决全部数据覆盖问题。

## 产品设计与验收

拟议分镜工具为每个镜头保存原始角色卡、场景卡和前镜头，允许用户选择“继续上一镜”或“从场景卡重新生成”。每隔若干镜头重新锚定，而非无限回灌。

用 10 个五镜头故事评测：镜头指令完成、人物关键特征、道具状态、光源方向、颗粒累积、故事事实冲突。把“人物换了外套”“门在相反方向”“道具凭空出现”列成可回溯错误。

从同一电影抽数据时按连续片段划分训练/测试，不能随机拆相邻帧，否则测试答案可能已以近似帧出现。若要证明跨风格能力，应另外使用训练外的原创角色与场景。

来源：[模型卡快照](sources/model-cards/akhaliq__Qwen-Image-2.1-Next-Scene-LoRA.md)。
