# LightX2V 代码接入

已把 [ModelTC/LightX2V](https://github.com/ModelTC/LightX2V) 引入为独立、固定版本的上游源码仓库。我们维护资料、入口和实验配置，上游保留原目录和文件关系。

## 为什么采用完整源码加浅历史

本次固定版本有 4,076 个普通 Git 文件，Git blob 内容合计 **27,363,868 字节，约 27.4 MB**。这个数字不包括 `.git`、子模块内容、模型权重、训练数据、Python/CUDA 依赖和运行结果。

源码体量足以直接保留，无需手动抽取 `lightx2v_train` 的几个文件。训练仍依赖公共配置、注册机制、模型适配、Diffusers、数据处理和分布式逻辑；抽取会增加检查遗漏的成本。

当前采用：**完整主仓库工作目录 + 一层浅历史 + 固定 commit + 子模块按需 + 大资源外置**。没有安装训练环境，没有下载模型或数据，没有执行训练/推理。

## 本地结构

```text
Qwen-image/
├── 技术文档、专项优化案例、资料索引
└── code/
    ├── README.md                  # 接入与维护约定
    ├── READING_MAP.md             # 问题、配置、代码入口
    ├── upstream.lock.json         # 上游 URL、commit、子模块版本
    ├── sync_upstream.py           # 获取/验证该固定版本
    ├── experiments/
    │   └── README.md              # 自己的配置与实验放这里
    └── upstream/
        └── LightX2V/             # 独立 Git 仓库，完整主仓库源码
            ├── lightx2v/
            ├── lightx2v_train/
            ├── lightx2v_rl/
            ├── configs/
            ├── scripts/
            ├── third_party/
            └── 其他原始目录
```

当前版本：`ec8e9e540df96d62615282c797a99f426ad724c6`，记录日期 2026-12-11。上游处于 detached HEAD，避免日常 `pull` 无意改变研究基线。完整信息见 [upstream.lock.json](upstream.lock.json)。

同一锁文件还记录网页需要的 Qwen 官方仓库：`QwenLM/Qwen-Image-2.1`，固定版本 `ab96caa944157ca28a4f36b695c3047549f48f98`，恢复位置为本项目的 `Qwen-Image-2.1/`。两个 checkout 都被忽略，不会以嵌套仓库形式推送。

**这两个本地源码目录需要保留，也是网页构建的输入。** 构建脚本从中生成可浏览的源码快照，文档里的文件链接才能支持按行查看、下载原文和跳转到上游固定提交。构建会核对锁文件中的 commit，并检查已跟踪文件是否有本地改动，避免把修改后的代码标成上游原文。Git 忽略仅控制提交范围；在新机器上先用恢复脚本取回源码，再构建网页。

`code/.gitignore` 排除了上游 checkout 和大资源目录；将来把资料项目纳入 Git 时，提交锁文件和接入脚本即可，其他机器再还原源码。不需要将上游数千文件再复制提交一次，也没有在整个工作区新建 Git 仓库。

## 如何查看和还原

已经获取源码，可以直接打开 [LightX2V](upstream/LightX2V/README_zh.md)。优先按 [READING_MAP](READING_MAP.md) 阅读，不必顺着数千个文件看。

在本目录运行，路径与 Windows/Linux 均兼容；仅依赖 Python 3.10+ 和 Git：

```bash
# 只核验本地版本、文件和改动状态，不联网
python sync_upstream.py --check

# 缺源码时获取两个仓库的固定提交；不会自动升级到最新 main
python sync_upstream.py
```

脚本不会安装依赖、初始化子模块、下载模型、下载数据或运行训练。有未提交改动时会停止，不会 reset/清理你的文件。

## 这个框架包含什么，没有包含什么

| 内容 | 本次确认情况 |
|---|---|
| Qwen-Image-2.1 加速推理 | 有专用 runner、network、配置及文生图/编辑脚本 |
| 2.1 文生图/编辑 LoRA 训练 | 有 `qwen_image_2_1` 模型适配和 Flow Matching LoRA 配置 |
| 全参数更新的通用训练路径 | 框架有 `full` 训练分支；不等于已具备官方从零预训练完整配方 |
| 蒸馏、少步、RL 的工程框架 | 有训练器、部分模型适配和专门配置；并非每个方法都支持每个模型 |
| 前面所有专项 LoRA 的原始训练配方 | 没有全部收录，需要按各案例的数据、训练器、权重格式分别适配 |
| 所有数据集的下载与清洗 | 没有，公开数据只是来源，需要构造成框架接受的记录 |
| 2.1 原始完整预训练数据 | 没有 |
| 3.0 官方训练实现 | 本次未确认到，不能由 2.1 代码推定 |
| 已配置好的本机训练运行时 | 尚未安装，代码可读不代表当前 Windows 环境可直接训练 |

## 依赖也要保留边界

固定 LightX2V commit 只锁定了这个仓库，**没有自动锁住 PyTorch、Diffusers、Transformers、CUDA 和驱动**。2.1 训练适配器直接导入 Diffusers 的 `QwenImage21Pipeline`、`QwenImage21Transformer2DModel`、`AutoencoderKLQwenImage21`，实现并不全在 LightX2V 内。

因此应先选择一个任务，再单独准备它的环境。推理、普通 LoRA 训练、RL 和 reward 服务不应为了“都有”而强装在同一环境。运行验证后再保存对应依赖版本、硬件和容器镜像信息；当前没有伪造一个未经验证的全能 requirements 锁文件。

运行环境与源码研究可分开：源码在 Windows 阅读，GPU 任务按上游支持情况使用 Linux、容器或远端服务器。RL README 明确以 Linux/Bash 为运行基础；普通训练也需要单独核验目标硬件和依赖组合。

## 子模块按任务初始化

本次保留五个子模块的 Git 引用，但没有递归下载。机器人仿真相关子模块与目前 Qwen 图像研究无关。

如果后来选择依赖 verl-omni 的 RL 配方，先查看 [RL README](upstream/LightX2V/lightx2v_rl/README.md)，再从 **LightX2V 根目录**执行：

```bash
git submodule update --init --depth=1 -- third_party/verl-omni
```

这会使用父仓库记录的子模块 commit；不要添加 `--remote` 去追子模块最新分支。普通阅读和当前 LoRA 源码核验不要求先下载全部子模块。

## 自己的改动放在哪里

1. **仅换任务、数据、训练参数：** 把配置放入 `experiments/`，沿用上游入口。
2. **数据格式不一致：** 在外层增加数据转换器，转换成当前加载器接受的字段；同时保留来源、划分和授权记录。
3. **框架确实缺接口：** 才在上游 checkout 创建本地分支改最小范围，并保存补丁或 fork commit。不要复制整个训练器到资料目录另养一套。
4. **需要上游新功能：** 新 commit 作为新的研究基线审查和验证后再更新锁文件；不自动跟随 main。

有关原始数据记录与启动目录的细节，见 [experiments/README.md](experiments/README.md)。这能保留上游的依赖关系，同时让我们真正需要维护的内容保持很少。
