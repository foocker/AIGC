# Qwen-Image-2.1 与 3.0：技术问题与资料索引（填写中）

整理日期：2026-12-11。

P21 和 P30 分别记录 2.1 与 3.0 的技术问题，T 记录训练、数据制作与评测问题。问题表的 S、D、R 编号分别指向技术来源、公开数据集和数据制作工具。有答案链接的条目可直接阅读，标为“待填写”的条目可先查对应资料。

代码阅读入口：[LightX2V 接入说明](code/README.md)、[问题到代码的阅读导航](code/READING_MAP.md)。源码位于 `code/upstream/LightX2V/`。

## 1. 版本与公开程度

| 版本 | 研究重点 | 资料入口 | 开源情况 |
|---|---|---|---|
| Qwen-Image-2.1 | 生成与编辑统一、透明图、多参考图与推理效率 | 官方博客、GitHub、HF/ModelScope 模型卡、配置与推理实现 | 权重、配置与推理代码已开放；完整预训练数据与训练配方未开源 |
| Qwen-Image-2.1-Turbo | 少步生成与编辑 | 官方模型卡与主仓库示例 | 8 步权重与采样配置已开放；完整蒸馏数据与训练配方未开源 |
| Qwen-Image-3.0 | 长指令、密集文字、复杂版面与知识表达 | 官方博客与示例 | 模型权重、完整训练代码与训练数据未开源 |
| 2025 原版 Qwen-Image | 原始建模、数据制作、训练阶段与评测 | Technical Report、官方代码与模型卡 | 代码与模型权重已开放；完整原始预训练数据未开源 |

## 2. Qwen-Image-2.1 针对的问题

研究目的：理解生成与编辑统一后，模型如何兼顾推理效率、透明素材、多参考图和编辑一致性。

| ID | 问题 | 官方能力与示例 | 资料入口 | 答案 |
|---|---|---|---|---|
| P21-01 | 图像模型参数规模、计算及部署负担 | 7B 视觉生成主干，32 层 Single-Stream DiT | S01、S03、S05 | 待填写 |
| P21-02 | 多参考图下条件计算重复、推理成本高 | 混合粒度注意力、前缀 KV Cache | S01、S05、S06 | 待填写 |
| P21-03 | 文生图与编辑需要不同模型/流程 | 在同一模型中整合生成与编辑 | S01、S03、S05 | 待填写 |
| P21-04 | 普通图像模型不能直接产出透明素材 | 原生 RGBA/透明背景生成，包括多元素透明图 | S01、S03 | 待填写 |
| P21-05 | 编辑透明图时丢失透明背景或图层内容 | 透明主体表情、图层内文字编辑示例 | S01、S03 | 待填写 |
| P21-06 | 从 RGB 照片提取可复用主体 | 输入 RGB，输出带 alpha 的主体素材 | S01、S03 | 待填写 |
| P21-07 | 多主体、多商品、多部件参考难以结合 | 最多 10 张参考图；多人合照、穿搭、室内陈设示例 | S01、S03 | 待填写 |
| P21-08 | 局部修改对象和区域表达不明确 | 圈选、涂抹、原图加独立 mask 输入 | S01、S03、S05 | 待填写 |
| P21-09 | 人像编辑后身份特征漂移 | 增强面部特征保留 | S01、S03 | 待填写 |
| P21-10 | 商品编辑后文字、纹理、形态变化 | 增强商品一致性 | S01、S03 | 待填写 |
| P21-11 | 文字内容、字体与整体版式不协调 | 文字渲染与排版美学示例 | S01、S03 | 待填写 |
| P21-12 | 人像光影、皮肤及局部细节缺少真实感 | 人物照明与纹理展示 | S01、S03 | 待填写 |
| P21-13 | 通用编辑难以覆盖复杂任务 | 全景图、信息图、人物设定到分镜等示例 | S01、S03 | 待填写 |
| P21-14 | 高质量生成/编辑需要较多去噪步 | Turbo 支持 8 步生成与编辑 | S04、S03 | 待填写 |

专项研究：纹理网格、曝光、视角控制、角色一致性、涂鸦插入、物体消除与少步推理，见[专项优化案例总览](专项优化案例/README.md)。

## 3. Qwen-Image-3.0 针对的问题

研究目的：理解长指令、密集文字、复杂版面和知识表达如何共同影响图像生成。

| ID | 问题 | 官方能力与示例 | 资料入口 | 答案 |
|---|---|---|---|---|
| P30-01 | 长指令承载不了复杂版面细节 | 最大 4.5k token 输入 | S02 | 待填写 |
| P30-02 | 同一画布上多主题、多板块容易相互干扰 | 一次生成九宫格复杂信息图，示例描述约 3.7k token | S02，“内容丰实” | 待填写 |
| P30-03 | 层层嵌套界面难以保持层级与空间关系 | VSCode → 聊天界面 → 微信 → 海报的嵌套示例 | S02，“内容丰实” | 待填写 |
| P30-04 | 高密度页面中的小字号文字难以读清 | 支持 10px 小字；信息图示例 | S02，“细节真实” | 待填写 |
| P30-05 | 数学公式、上下标、希腊字母及多行对齐易错 | 学术论文页面与 LaTeX 风格公式展示 | S02，“细节真实” | 待填写 |
| P30-06 | 文字与纸张材质、印刷效果难以统一 | 报纸密集文字及纸张效果 | S02，“细节真实” | 待填写 |
| P30-07 | 书页上的自然批注与原页面结合困难 | 红色手写批注、下划线、圈画、箭头与评语 | S02，“细节真实” | 待填写 |
| P30-08 | 毛孔、发丝、其他物体微观纹理不自然 | 高细节人像与物体示例 | S02，“细节真实” | 待填写 |
| P30-09 | 修复破损画作时笔触、风格与构图不一致 | 传统画作补全与修复示例 | S02，“细节真实” | 待填写 |
| P30-10 | 多语言字形和语言渲染覆盖不足 | 支持 12 种语言，示例含日文、韩文、西班牙文 | S02，“知识厚实” | 待填写 |
| P30-11 | 风格范围、字体与界面视觉知识不足 | 覆盖多种字体、100+ 艺术风格和多种 UI | S02，“知识厚实” | 待填写 |
| P30-12 | 参考图与专业标签、细节视图、比例尺难以结合 | 基于昆虫照片生成专业信息图 | S02，“知识厚实” | 待填写 |
| P30-13 | 图像内容缺少实时外部知识 | 联网天气图、特定形象创作示例 | S02，“知识厚实” | 待填写 |

研究重点包括长指令的组织方式、小字与公式的可读性、多语言覆盖，以及知识检索与图像生成的衔接。

## 4. 训练、数据制作与评测：待研究问题清单

训练相关问题沿数据来源、样本制作、训练和评测排列。已有初稿可从[训练与部署](主线/03_训练与部署.md)按任务查阅。

| ID | 问题 | 研究内容 | 资料入口 | 答案 |
|---|---|---|---|---|
| T01 | 预训练图文数据来自哪里、覆盖哪些领域 | 数据来源、授权、领域比例、分辨率和语言分布 | S07、D01、D09、D10、D23、D25 | [原版数据与选材笔记（初稿）](T01_高质量数据来源与领域覆盖.md) |
| T02 | 数据清洗与质量控制 | 去重、损坏图、低质量图、图文不匹配及异常样本的过滤依据 | S07、D01、D02、D23、D25 | [七阶段过滤与样本取舍（初稿）](T02_高质量数据选材与验收.md) |
| T03 | 图像 caption 如何准备 | 原始 caption、重新描述、专有名词和可见文字的保留 | S07；D01、D06 | 待填写 |
| T04 | 中英文字、罕见字、数字与符号的数据覆盖 | 字库、语料、语言/字符频率、字体授权及组合覆盖 | S07；D05、D06、R01、R02 | 待填写 |
| T05 | 简单字形到复杂版面的训练数据 | 字形图、自然场景文字、海报、PPT、文档/UI 样本 | S07；D05、D07、D08 | 待填写 |
| T06 | 长文本、小字、公式与多区域排版数据 | 文本长度、字号、框位置、阅读顺序、公式/标注真值 | S02、S07；D07、D19、D20 | 待填写 |
| T07 | RGB/RGBA 与透明边缘训练数据 | alpha 来源、前景背景、半透明、细边缘及重建样本 | S01、S05、D11、R05 | [抠图数据与换底白边（初稿）](T07_Matting与透明素材数据.md) |
| T08 | 图像编辑三元组如何制作 | 原图、指令、目标图的关系，哪些部分允许改变 | D01—D04、D23、D24、D25 | [一对图的三条指令（初稿）](T08_高质量图像编辑配对制作.md) |
| T09 | mask、圈选、涂抹等交互数据 | 标记图与干净原图、mask 含义、目标区域及背景真值 | S01；D03、D14、D22 | 待填写 |
| T10 | 人像/商品一致性数据 | 同身份/同 SKU 的多状态、多环境、多视图组及元数据 | S01；D12、D13 | 待填写 |
| T11 | 多参考图的组织与绑定 | 每张参考图角色、顺序、目标图、跨图对应关系 | S01、S05；D12、D13 | 待填写 |
| T12 | 分镜、场景推进和连续编辑数据 | 帧对、镜头指令、角色/场景组、片段来源 | D15；专项案例 09 | 待填写 |
| T13 | 风格、纹理、曝光和修复数据 | 源图与目标图配对、风格标签、局部细节与退化类型 | D23、D24、D25、专项案例 01—05、R04 | [选片与修复配对（初稿）](T13_修图风格纹理与修复数据.md) |
| T14 | SFT、偏好学习与强化学习数据 | 优选/劣选、平局、全不满意、奖励维度及标注可靠性 | S07、S09；D16、D17 | 待填写 |
| T15 | 少步蒸馏数据 | 教师/学生版本、提示词、采样轨迹、噪声节点及任务覆盖 | S04、S09；专项案例 11—15 | 待填写 |
| T16 | 多分辨率、多宽高比与课程数据 | 各训练阶段的数据范围、采样配比和分辨率分布 | S07；各训练项目配置 | 待填写 |
| T17 | 训练/验证/测试如何划分 | 去重单位、同人物/商品/片段的分组规则及泄漏记录 | D03、D13—D15、D18—D21 | 待填写 |
| T18 | 评测数据是否对应真实技术目标 | 文字、构图、身份、背景、透明、空间关系的独立测试 | D18—D21；S12 | 待填写 |
| T19 | 完整权重、LoRA、训练代码与训练数据能否对应 | 基座 commit、训练配置、实际样本范围、checkpoint 与导出记录 | S03—S06、S08—S10 | 待填写 |
| T20 | 3.0 的训练改进是否有独立证据 | 3.0 专属论文、消融实验、训练数据披露及实现代码 | S02、S11 | 待填写 |

## 5. 公开数据集目录

研究人工调色和修图师风格时，可从 PPR10K 开始。需要自然语言指令和工具参数时，先看其衍生数据 MMArt-PPR10k。做配对验收时，按任务检查重复图、指令错配和改动范围。见 [T02 数据清洗与质量控制](T02_高质量数据选材与验收.md)。

### 5.0 优先抽样的传统配对数据

| ID | 数据与 URL | 基本介绍、公开形态 | 适合研究的问题 | 当前安排与许可 |
|---|---|---|---|---|
| D23 | [PPR10K](https://github.com/csjliang/PPR10K) | 11,161 张 4K—8K RAW 人像，1,681 组；三位修图师各提供全量目标；人物二值 mask、XMP | 曝光、色彩、肤色、组内一致性 | 优先抽样；数据限非商业研究，代码 Apache-2.0 |
| D24 | [MIT-Adobe FiveK](https://data.csail.mit.edu/graphics/fivek/) | 5,000 张 RAW 照片，五套人工修图结果；Lightroom 调整记录与场景信息 | 摄影色调调整、真实图像修图配对 | 同类补充候选，先审样；按官网研究用途协议使用 |
| D25 | [MMArt-PPR10k / HF](https://huggingface.co/datasets/JarvisArt/MMArt-PPR10k)；[独立说明](D25_MMArt-PPR10k_指令与修图参数配对.md) | PPR10K 衍生版；4,055 个 global 图像对，长中短英文指令、Lua/XMP | 指令修图、曝光色彩、修图工具参数预测 | 优先审样；HF 标注 Apache-2.0，原图按 PPR10K 协议 |

抠图训练和测试各用哪些数据，见 [T07 RGB/RGBA 与透明边缘训练数据](T07_Matting与透明素材数据.md)。从原图、指令和目标图做一条训练记录，见 [T08 图像编辑三元组如何制作](T08_高质量图像编辑配对制作.md)。

OmniEdit、AnyEdit、UltraEdit、HQ-Edit、RealEdit 已看的样本不太满意。SEED-Data-Edit 只抽看了两张，先放在备查里。

### 5.1 通用生成与指令编辑（备查）

| ID | 数据与 URL | 基本介绍、公开形态 | 适合研究的问题 | 许可与数据说明 |
|---|---|---|---|---|
| D01 | [OpenGPT-4o-Image](https://huggingface.co/datasets/WINDop/OpenGPT-4o-Image) | 约 8 万条，文生图/编辑各约 4 万；11 个领域、51 个子任务；提供图像压缩包、生成与编辑标注 | 备查；复杂指令、文字、风格、科学图示、编辑配对制作 | Apache-2.0；GPT-4o 合成数据 |
| D02 | [OmniEdit-Filtered-1.2M](https://huggingface.co/datasets/TIGER-Lab/OmniEdit-Filtered-1.2M) | train 1,202,797 条，dev 700 条；源图、编辑图、指令列表及质量评分；Parquet | 本轮不优先；保留任务字段与样本筛选入口 | MIT；提供字段与子集 |
| D03 | [MagicBrush](https://huggingface.co/datasets/osunlp/MagicBrush) | 人工标注编辑；train 8,807、dev 528、test 1,053 个编辑轮次；含输入图、mask、指令、目标图、轮次 | 备查，先审样；单轮、多轮、有 mask/无 mask 编辑 | CC BY 4.0；规模按编辑轮次统计 |
| D04 | [InstructPix2Pix CLIP-filtered](https://huggingface.co/datasets/timbrooks/instructpix2pix-clip-filtered) | 313,010 条；原始描述/图、编辑指令、编辑后描述/图 | 备查；合成编辑三元组 | 自定义许可，见[项目](https://github.com/timothybrooks/instruct-pix2pix) |

数据构建资料：D01 的[数据构建项目](https://github.com/NROwind/OpenGPT-4o-Image)、D02 的[项目页](https://tiger-ai-lab.github.io/OmniEdit/)、D03 的[项目仓库](https://github.com/OSU-NLP-Group/MagicBrush)。

### 5.2 文字、文档、UI 与一般视觉原料

| ID | 数据与 URL | 基本介绍、公开形态 | 适合研究的问题 | 许可与数据说明 |
|---|---|---|---|---|
| D05 | [AnyWord-3M](https://modelscope.cn/datasets/iic/AnyWord-3M/summary) | AnyText 公开的大规模文字图像数据，约 300 万规模；下载与组织说明见[项目](https://github.com/tyxsspa/AnyText) | 训练候选/原料；场景文字、字形、位置与多语言覆盖 | ModelScope 标注 Apache License 2.0 |
| D06 | [TextCaps 官方](https://textvqa.org/textcaps/)；[HF 入口](https://huggingface.co/datasets/HuggingFaceM4/TextCaps) | 真实场景图像与需要读取图中文字才能理解的描述 | 原料；OCR 关联 caption、图文信息一致性 | CC BY 4.0；原始任务为图像描述 |
| D07 | [DocLayNet](https://huggingface.co/datasets/docling-project/DocLayNet)；[官方项目](https://github.com/DS4SD/DocLayNet) | 80,863 页，11 类版面框标注，来自 6 类文档 | 原料；页面分区、标题/正文/表格/图像的布局研究 | CDLA-Permissive-1.0；文档版面标注 |
| D08 | [WebSight](https://huggingface.co/datasets/HuggingFaceM4/WebSight) | 合成网页代码与截图；v0.2 为 1,922,671 条，v0.1 为 822,987 条 | 原料；网页/UI 图像、结构化代码与视觉布局对应 | CC BY 4.0；v0.2 含真实图片；原始任务为截图到代码 |
| D09 | [COCO 下载](https://cocodataset.org/#download) | 实景图像、caption、实例分割、关键点等，按年度版本下载 | 原料；通用图文、对象、mask、编辑样本来源 | 标注与原图分别授权；按年度版本组织 |
| D10 | [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) | 大规模真实图像及类别、框、实例分割等多种标注 | 原料；对象插入/消除、形状与场景数据 | 原图与标注分别授权；记录逐图来源与署名 |
| D11 | [DIS5K / DIS 官方项目](https://github.com/xuebinqin/DIS) | 前景/背景二分割数据，项目提供 DIS5K 下载入口及二值掩码 | 辅助原料；前景定位与二值分割；Matting 另选连续 alpha 数据 | 独立 Terms of Use；提供二值前景掩码 |

### 5.3 视角、角色、涂鸦与分镜专项数据

| ID | 数据与 URL | 基本介绍、公开形态 | 适合研究的问题 | 许可与数据说明 |
|---|---|---|---|---|
| D12 | [Dome-Objaverse](https://huggingface.co/datasets/zeyuanyin/Dome-Objaverse) | 83,296 个 Objaverse 物体，每个 48 个视角；相机半球面渲染 | 原料；同物体多视角、视角标签、相机控制配对 | 渲染数据 CC BY 4.0；源 3D 资产按各自许可使用 |
| D13 | [qwen21-multiple-angles-train-v2](https://huggingface.co/datasets/akhaliq/qwen21-multiple-angles-train-v2) | 仓库 16,670 对，18 个 Parquet 分片；输入 PNG、目标 PNG、caption、来源 | 训练候选；直接研究 2.1 视角 LoRA 配对 | v2 LoRA 使用 13,328 对训练；另有 3,342 对真实背景补充；按来源区分许可 |
| D14 | [doodle-in-pairs](https://huggingface.co/datasets/ML-Intern-lab/doodle-in-pairs) | 对应 Doodle-in LoRA；模型卡报告 6,042 对；含制作脚本、样本与评测输出 | 训练候选；涂鸦标记、物体插入、背景保留 | 数据来源与署名见[模型卡](https://huggingface.co/ML-Intern-lab/Qwen-Image-2.1-doodle-in-LoRA) |
| D15 | [qwen21-next-scene-train](https://huggingface.co/datasets/akhaliq/qwen21-next-scene-train)；[原始帧对](https://huggingface.co/datasets/akhaliq/qwen21-next-scene-pairs-raw) | 模型卡报告 1,144 对；两部 Blender 开放电影的场景推进帧对与导演式描述 | 训练候选；下一镜头、场景推进、连续编辑 | 作品来源与署名见[模型卡](https://huggingface.co/akhaliq/Qwen-Image-2.1-Next-Scene-LoRA) |

### 5.4 人类偏好与奖励数据

| ID | 数据与 URL | 基本介绍、公开形态 | 适合研究的问题 | 许可与数据说明 |
|---|---|---|---|---|
| D16 | [ImageRewardDB](https://huggingface.co/datasets/zai-org/ImageRewardDB) | 作者描述约 13.7 万对专家比较，包含提示词及生成结果的偏好信息 | 偏好；奖励模型、图文对齐与审美选择 | Apache-2.0；图片源于 DiffusionDB，元数据与原图分别授权 |
| D17 | [Pick-a-Pic v1](https://huggingface.co/datasets/pickapic-anonymous/pickapic_v1) | 用户对两张生成图的比较；train 583,747 条，含 caption、两图、偏好标签等 | 偏好；成对选择、偏好学习和数据划分 | 许可未注明；版本 v1 |

### 5.5 测试集与训练流程样例

| ID | 数据与 URL | 基本介绍、公开形态 | 适合研究的问题 | 许可与数据说明 |
|---|---|---|---|---|
| D18 | [Qwen-Image-Bench / HF](https://huggingface.co/datasets/Qwen/Qwen-Image-Bench)；[ModelScope](https://www.modelscope.cn/datasets/Qwen/Qwen-Image-Bench) | 1,000 条专家双语提示；多维图像质量评测；另有评分模型 | **评测**；质量、美学、创意、现实知识与细分能力 | Apache-2.0；配套评分模型见 S12 |
| D19 | [LongText-Bench](https://huggingface.co/datasets/X-Omni/LongText-Bench) | 长文本渲染，含中英文提示；英文、中文 JSONL 文件各 160 行 | **评测**；长文、标签、海报、幻灯等文本任务 | Apache-2.0；按语言文件统计提示词 |
| D20 | [AnyText-benchmark](https://modelscope.cn/datasets/iic/AnyText-benchmark/summary) | 场景文字生成/编辑评测；下载和中英子集说明见 AnyText 项目 | **评测**；文字内容、位置与图像质量 | Apache License 2.0；文字生成与编辑测试集 |
| D21 | [GEdit-Bench](https://huggingface.co/datasets/stepfun-ai/GEdit-Bench) | Step1X-Edit 发布的通用图像编辑基准；Arrow 数据文件 | **评测**；真实使用导向的编辑任务 | MIT；Step1X-Edit 发布的编辑基准 |
| D22 | [LightX2V_train_data_examples](https://github.com/ModelTC/LightX2V_train_data_examples) | `dataset_v1` 19 条训练/4 条验证；`dataset_edit` 20 条训练/2 条验证；另有视频样例 | **流程样例**；学习字段、加载器和最小跑通 | 许可未注明；小规模训练与验证样例 |

## 6. 数据制作工具与工程入口

研究目的：为文字合成、分割、修复、渲染和标注等数据制作任务定位工具与代码。

| ID | 入口 | 基本用途 | 研究重点 |
|---|---|---|---|
| R01 | [TextRecognitionDataGenerator](https://github.com/Belval/TextRecognitionDataGenerator) | 合成文字图像、语言/字体等可控条件 | 是否覆盖需要的语言、字形标注与复杂版面 |
| R02 | [Noto CJK](https://github.com/notofonts/noto-cjk)；[Google Fonts](https://github.com/google/fonts) | 多语言字形和字体资源 | 字体文件许可、字符覆盖、字体版本 |
| R03 | [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) | 文字检测、识别、文档解析相关工具 | 输出框/文字的准确性及作为标注工具的误差 |
| R04 | [LaMa](https://github.com/advimman/lama) | 图像区域补全相关实现；Doodle 数据制作引用的工具 | 生成的背景是否引入伪影或改变其他对象 |
| R05 | [SAM 2](https://github.com/facebookresearch/sam2) | 图像/视频分割相关代码与模型 | mask 质量、细边缘、与真实 alpha 的区别 |
| R06 | [Blender](https://www.blender.org/)；[Blender Open Movies](https://studio.blender.org/films/) | 3D 多视角、渲染与开放电影资料入口 | 相机/对象元数据、作品和资产许可 |
| R07 | [Poly Haven](https://polyhaven.com/) | HDRI、材质和 3D 资产 | 场景、全景、渲染数据的原始来源与具体资产记录 |
| R08 | [Label Studio](https://github.com/HumanSignal/label-studio) | 图像、区域、比较等标注工程入口 | 是否适合拟采集的偏好、对象和编辑目标字段 |

## 7. 官方技术与训练信息源

S 编号与前文问题表对应，用于定位博客、论文、模型配置和训练框架。答案文件中可进一步标注具体段落与代码位置。

| ID | 信息源与 URL | 研究内容 | 资料说明 |
|---|---|---|---|
| S01 | [2.1 官方博客](https://qwen.ai/blog?id=qwen-image-2.1) | 发布目标、结构关键词、生成/编辑/RGBA/多参考图示例 | Qwen-Image-2.1 发布资料 |
| S02 | [3.0 官方博客](https://qwen.ai/blog?id=qwen-image-3.0) | 长指令、小字、公式、纹理、多语言、知识及联网示例 | Qwen-Image-3.0 发布资料 |
| S03 | [2.1 GitHub](https://github.com/QwenLM/Qwen-Image-2.1)；[HF](https://huggingface.co/Qwen/Qwen-Image-2.1)；[ModelScope](https://modelscope.cn/models/Qwen/Qwen-Image-2.1) | 权重、使用方式、版本、许可及接口入口 | 2.1 基座模型与推理入口 |
| S04 | [2.1-Turbo 官方权重](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) | 官方八步版本、推荐采样配置 | 官方 8 步版本 |
| S05 | [模型索引](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/model_index.json)；[主干配置](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/transformer/config.json)；[VAE 配置](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/vae/config.json) | 组件、形状、通道与结构参数 | 模型组件配置 |
| S06 | [Diffusers 2.1 主干固定提交](https://github.com/huggingface/diffusers/blob/aa974d5c837e748b8b75ed6192088db3910c489e/src/diffusers/models/transformers/transformer_qwenimage21.py)；[Diffusers](https://github.com/huggingface/diffusers) | 结构、条件组织、注意力、缓存与加载 | 固定提交的推理实现 |
| S07 | [Qwen-Image Technical Report，2025](https://arxiv.org/abs/2508.02324)；[本地 PDF](<Qwen-Image Technical Report.pdf>)；[原版仓库](https://github.com/QwenLM/Qwen-Image) | 原版架构、数据制作、训练阶段、后训练与评测背景 | 2025 原版技术报告与代码 |
| S08 | [AI-Toolkit](https://github.com/ostris/ai-toolkit) | 社区 2.1 LoRA 案例使用的训练框架；检索 `qwen_image_2` | 社区 LoRA 训练框架 |
| S09 | [LightX2V train](https://github.com/ModelTC/LightX2V/tree/main/lightx2v_train)；[RL](https://github.com/ModelTC/LightX2V/tree/main/lightx2v_rl) | 训练、LoRA、蒸馏、强化学习配置与数据入口 | 社区训练与强化学习框架 |
| S10 | [用户给出的 Diffusers 分支](https://github.com/naykun/diffusers/tree/qwen-image-2.1-upstream)；[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) | 新模型适配或 Qwen 系列训练的扩展研究入口 | 社区适配分支与训练框架 |
| S11 | [Qwen 官方 HF 模型目录](https://huggingface.co/Qwen)；[GitHub 组织](https://github.com/QwenLM) | 模型、论文与代码的发布动态 | 官方模型与代码目录 |
| S12 | [Qwen-Image-Bench 项目](https://github.com/QwenLM/Qwen-Image-Bench)；[论文](https://arxiv.org/abs/2605.28091) | 多维评测框架、评分模型与题目 | 测试题、评分模型与评测论文 |
| S13 | [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun) | PAI 的 ControlNet/少步适配相关实现 | 结构控制与少步推理实现 |
| S14 | [2.1 prompt_rewrite](https://github.com/QwenLM/Qwen-Image-2.1/tree/main/prompt_rewrite)；[本地副本](Qwen-Image-2.1/prompt_rewrite/README.md) | 文生图与编辑指令增强、系统提示、输入示例 | 提示词与指令增强工具 |

## 8. 逐项解析填写模板

每个 P21、P30 或 T 编号对应一份文档。文件按 `编号_主题.md` 命名，一级标题用该行的编号和原题。将该行的“待填写”替换为文档链接，尚未定稿时在链接文字中标明“初稿”。网页目录和文章标题从本表读取。

```markdown
# 条目编号与题目

## 研究目的

## 问题定义

## 当前答案与取舍

## 相关数据与代码

## 参考资料
```

## 9. 资料留存与阅读顺序

建议按 **S01/S02 → P21/P30 问题表 → S07 数据章节 → T01—T20 → 对应数据集与代码** 的顺序阅读，再将分析整理为独立答案文件。

拓展阅读：[综合草稿](Qwen-Image_技术拆解与六项能力落地.md)、[专项优化案例](专项优化案例/README.md)。

官方文章、数据卡与元数据快照保存在[技术资料索引来源](技术资料索引来源/manifest.json)，其中 `datasets_metadata.json` 记录数据仓库版本与元数据。
