# 07｜涂鸦引导局部生成：Doodle-in LoRA

对象：[ML-Intern-lab/Qwen-Image-2.1-doodle-in-LoRA](https://huggingface.co/ML-Intern-lab/Qwen-Image-2.1-doodle-in-LoRA)。输入照片上的洋红色轮廓与物体描述，在该位置生成物体。最值得研究之处是公开评测承认了“训练后并非所有设置都更好”。

## 与儿童绘画的关系

可以用来设计“在房间照片上画一把椅子的轮廓，把它变成椅子”的共创功能。它的训练目标是**单物体插入真实图像**，不是保留儿童笔触，也不是把整幅抽象涂鸦变成故事。儿童作品原意保留需要另做数据和评价。

## 训练如何定义任务

训练集 [doodle-in-pairs](https://huggingface.co/datasets/ML-Intern-lab/doodle-in-pairs) 基于 Open Images V7 构建 **6,042 对**样本。原物体区域扩张后用 LaMa 填掉，再画模拟涂鸦，目标是原物体图像。

模拟笔触按轮廓/细节/团块 **50%/30%/20%** 混合。标记为纯洋红 `RGB(255,0,255)`，笔宽与短边成比例并限制在 3—7px。指令为 `<doodle> Turn the magenta scribble into {caption}.`。这说明标记颜色、形态和文字共同构成任务协议。

训练使用 AI-Toolkit 的 `qwen_image_2`：**rank/alpha 32、AdamW8bit、lr 1e-4、batch 1、768px、2,000 步**。作者选择 step 500 作为评测中的最佳检查点。训练运行时间及 GPU 数字为作者报告，不能当作本地资源保证。

## 公开评测怎么读

160 对测试中有 40 对来自未在训练中出现的 23 个类别。以下均为作者报告：

| 设置 | 物体命中率 | 背景 PSNR ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| 基座，40 步，普通指令 | 66.9% | 18.55 | 0.3578 |
| Doodle LoRA，40 步 | 64.4% | 17.38 | 0.3644 |
| 基座 + Viggle，6 步，普通指令 | 65.6% | 17.98 | 0.3628 |
| Doodle + Viggle，6 步 | 67.5% | 17.63 | 0.3509 |

40 步时它没有全面战胜基座；6 步组合的命中率和 LPIPS 较好，但背景 PSNR 仍有取舍。不要把这些小幅差异写成未经显著性检验的确定收益。

## 接入容易踩的坑

仓库原始 AI-Toolkit 权重包含融合的 `gate_up` 命名，某些 Diffusers 加载路径会跳过它。作者提供 `doodle_in_lora_qwen21_gate_up_split.safetensors`；必须同时核对该转换文件对应的检查点，不能自动等同于 step 500。

如需叠加 Viggle，应加载各自适配器并使用 Viggle 的 scheduler/sigmas。退出 Turbo 时恢复基座 scheduler，避免上一次设置残留污染 40 步对照。

## 产品验证设计

拟议收集 60 张授权场景图及真实手绘轨迹，覆盖桌面、房间、户外，每张画一个目标。测四项：生成对象是否正确、轮廓跟随、接触阴影、非编辑区域改变。再单独测试不同笔宽/颜色、涂鸦越界和多物体输入。

儿童版交互应始终保留原画，提供候选而非覆盖；若系统只训练了单物体插入，界面就先限制为一个选区。该方案是产品设计，未进行儿童用户试验。

来源：[完整模型卡](sources/model-cards/ML-Intern-lab__Qwen-Image-2.1-doodle-in-LoRA.md)，包含数据、指标、失败边界和配置链接。
