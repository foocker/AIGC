# 从技术问题定位到 LightX2V 代码

基线：`ec8e9e540df96d62615282c797a99f426ad724c6`。以下链接都指向本地固定版本；这里只做阅读导航，不把框架可配置能力当作已经完成的实验。

## 先分清两条主线

**推理线：** 请求/脚本 → runner → 模型与权重 → scheduler/算子 → 输出。

**训练线：** YAML → 数据记录 → sample processor → 模型适配 → 训练器 → 优化器与 checkpoint。

`lightx2v/models/networks/qwen_image_21/` 是加速推理实现；`lightx2v_train/.../qwen_image_2_1.py` 则使用 Diffusers 组件做训练适配。不要把前者的推理代码当作自动支持反向传播的训练模型。

## 训练先读这七个入口

| 顺序 | 本地文件 | 先看什么 |
|---|---|---|
| 1 | [2.1 LoRA 配置](upstream/LightX2V/lightx2v_train/configs/train/flow/qwen_image_2_1_lora.yaml) | model.name、数据路径、processor、train_type、LoRA targets、scheduler |
| 2 | [训练入口](upstream/LightX2V/lightx2v_train/train.py) | 从配置构造数据、模型、trainer 的顺序 |
| 3 | [图像数据集](upstream/LightX2V/lightx2v_train/lightx2v_train/data/image_dataset.py) | `ImageDataset._normalize_record`、图片路径基准、source_images |
| 4 | [样本预处理](upstream/LightX2V/lightx2v_train/lightx2v_train/model_zoo/qwen_image/data_process.py) | `QwenImage21DataProcessor`、尺寸、源图/目标图处理 |
| 5 | [2.1 模型适配](upstream/LightX2V/lightx2v_train/lightx2v_train/model_zoo/qwen_image/qwen_image_2_1.py) | `QwenImage21Model`、条件编码、参考图 latent、`denoise` |
| 6 | [Flow Matching 训练器](upstream/LightX2V/lightx2v_train/lightx2v_train/trainers/flow_matching.py) | loss 调用、backward、梯度累积和 optimizer step |
| 7 | [公共训练基类](upstream/LightX2V/lightx2v_train/lightx2v_train/trainers/base.py) | LoRA/full 选择、优化器、验证、保存和恢复 |

需要看完整参数如何变成可训练状态，再读 [模型基类](upstream/LightX2V/lightx2v_train/lightx2v_train/model_zoo/base.py) 与 [公共能力适配](upstream/LightX2V/lightx2v_train/lightx2v_train/model_zoo/capability_adapters/common.py)。

## 推理与加速入口

| 研究问题 | 本地入口 |
|---|---|
| 官方推荐部署路径与模型下载 | [2.1 部署指南](upstream/LightX2V/scripts/qwen_image_21/README_zh.md) |
| 文生图与图像编辑如何发起 | [文生图脚本](upstream/LightX2V/scripts/qwen_image_21/qwen_image_21_t2i.sh)、[编辑脚本](upstream/LightX2V/scripts/qwen_image_21/qwen_image_21_i2i.sh) |
| 2.1 请求如何进入模型 | [runner](upstream/LightX2V/lightx2v/models/runners/qwen_image_21/qwen_image_21_runner.py)、[请求规范](upstream/LightX2V/lightx2v/models/runners/qwen_image_21/request_spec.py) |
| 推理模型主体 | [network/model.py](upstream/LightX2V/lightx2v/models/networks/qwen_image_21/model.py) |
| 条件、参考图和输入尺寸 | [input_utils.py](upstream/LightX2V/lightx2v/models/networks/qwen_image_21/input_utils.py)、[pre_infer.py](upstream/LightX2V/lightx2v/models/networks/qwen_image_21/infer/pre_infer.py) |
| attention、缓存与算子调用 | [transformer_infer.py](upstream/LightX2V/lightx2v/models/networks/qwen_image_21/infer/transformer_infer.py) |
| 2.1 LoRA 推理加载 | [lora.py](upstream/LightX2V/lightx2v/models/networks/qwen_image_21/lora.py) |
| 平台、量化、offload 等开关 | [2.1 配置目录](upstream/LightX2V/configs/qwen_image_21)、[平台配置](upstream/LightX2V/configs/platforms) |

## 与问题资料索引对应

| 文档主题 | LightX2V 中可研究部分 | 还需要外部资料 |
|---|---|---|
| 2.1 文生图/图像编辑 | 训练 adapter、inference runner、配置与数据 processor | 官方权重、Diffusers 实现、真实任务数据 |
| 多参考图与局部修改 | source_images、条件编码、参考 latent 与尺寸检查 | 参考图绑定的数据定义、mask 表达及专项评测 |
| LoRA/full 训练 | train_type、可训练参数选择、训练器与 checkpoint | 已验证的任务配置、环境和足够数据；不等于官方预训练复现 |
| 蒸馏与 RL | [训练器目录](upstream/LightX2V/lightx2v_train/lightx2v_train/trainers)、[RL 模块](upstream/LightX2V/lightx2v_rl/README.md) | 方法对具体模型的适配、教师/reward 权重、实际训练数据 |
| 纹理/曝光/风格/视角等专项优化 | 可复用部分训练基础设施 | 各案例的数据构造、目标模块、训练方法和权重加载约定 |
| 数据制作 | [data](upstream/LightX2V/lightx2v_train/lightx2v_train/data)、[预处理工具](upstream/LightX2V/tools/preprocess) | 数据来源、任务配对、清洗、标注、许可；框架不全部代办 |
| 3.0 细节与训练 | 当前不认定已有对应实现 | 等待/核验官方公开材料，不从 2.1 类名推导 |

## 两个已经看到的路径陷阱

- `run_qwen_image_t2i_lora.sh` 当前默认指向 `qwen_image_lora.yaml`，不是 `qwen_image_2_1_lora.yaml`；文件名里有 Qwen 不代表选中了 2.1。
- 普通训练入口的工作目录是 `lightx2v_train/`；RL README 要求从 LightX2V 根目录执行。照搬相对路径容易把两套入口弄混。

继续阅读时，优先记“类/函数在哪里、输入输出是什么、依赖谁”，原理可以回填到[技术问题索引](../Qwen-Image-2.1与3.0_技术问题与数据资料索引.md)。不需要先改动上游才能做这项研究。
