# 外层实验目录

本目录保存我们自己的配置、数据转换代码、任务描述和实验记录。模型权重、大数据、训练结果放到独立资源目录，通过绝对路径或明确环境配置接入。

## 第一个实验的起点

先从上游 [qwen_image_2_1_lora.yaml](../upstream/LightX2V/lightx2v_train/configs/train/flow/qwen_image_2_1_lora.yaml) 复制一份配置到这里，再改任务所需参数。当前没有选定数据和 GPU，因此没有生成一个假装可以直接训练的占位配置。

至少核对：

- `model.name: qwen_image_2_1`，以及真实存在的 `pretrained_model_name_or_path`。
- `data.processor.name`、图像尺寸与参考图缩放。
- `data.train.data_path` 和 `data.val.data_path` 均为列表，填入对应 JSONL 清单的路径。使用绝对路径可避免启动目录变化影响定位。
- 训练类型、LoRA targets、步数与验证频率。
- `training.output_dir` 和 `inference.output_dir`，指向外部结果目录。
- `resume.auto_resume`，避免新任务误接旧任务检查点。

运行任务前再冻结该实验所用的依赖版本和硬件记录。本次只完成源码引入，未安装或启动训练。

## 当前图像加载器的真实字段

以下字段来自固定版本的 [`ImageDataset._normalize_record`](../upstream/LightX2V/lightx2v_train/lightx2v_train/data/image_dataset.py#L93)。编辑数据的实际目录和清单示例见 [T08](../../T08_高质量图像编辑配对制作.md#从样本目录生成一条训练记录)。

文生图训练记录：

```json
{"target_image":"images/001.png","prompt":"A blue ceramic cup on a wooden table"}
```

编辑训练记录：

```json
{"source_images":["sources/001.png"],"target_image":"targets/001.png","prompt":"Change the cup to blue"}
```

`source_images` 是列表。图片可以写绝对路径，或写相对于 **JSONL 所在目录**的路径。`target_height` 和 `target_width` 是可选字段。来源、授权、分组等研究元数据保留在外层数据清单中，常规训练样本只接收加载器映射的字段。

因此 HF 数据集字段如 `src_img/edited_img/edited_prompt_list` 或 `input_png/target_png/caption` 不能直接冒充已经兼容。转换器应写在这里，保留原始数据来源，再输出加载器需要的 JSONL 和图像文件。

## 启动位置

选好环境、数据并完成配置后，使用上游原入口。下面仅展示位置关系，配置文件尚需按任务创建：

```bash
cd /absolute/path/to/Qwen-image/code/upstream/LightX2V/lightx2v_train

torchrun --standalone --nproc_per_node=1 train.py \
  --config /absolute/path/to/Qwen-image/code/experiments/my_qwen21_lora.yaml
```

工作目录留在上游训练目录，配置与结果可以在外部，不需要修改原始 bash 脚本的 GPU 编号和固定 `/data/...` 路径。若选择 RL，改按 RL README 的根目录约定启动。

## 每次实验应留下什么

一份最终展开的配置、LightX2V commit、外部依赖版本、数据 manifest/划分、模型及 LoRA 文件校验值、运行日志、固定验证集结果。已产生的运行结果不与上游源文件混放。

若确需修改训练代码，先记录“现有接口为什么不够”，再创建上游工作分支与最小补丁；保留原始锁定基线以供比较。
