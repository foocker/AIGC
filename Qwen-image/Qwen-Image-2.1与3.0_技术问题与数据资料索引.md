# Qwen-Image-2.1 与 3.0：技术问题、训练数据及信息源索引

整理日期：2026-12-11。用途：供后续人工逐项阅读、解析和补充证据。

代码已按固定版本引入：[LightX2V 接入说明](code/README.md)、[问题到代码的阅读导航](code/READING_MAP.md)。完整主仓库源码保留在 `code/upstream/LightX2V/`，不需要从各目录手工抽文件。

本文只列**要解决的问题、官方披露的能力、研究入口、数据集与待查事项**，不展开架构原理、损失函数、训练步骤或具体解法。表内“待填”保留给后续人工分析。

“解决的问题”指官方发布所针对的目标，不表示所有样本均已解决。**2.1、3.0、2025 年原版 Qwen-Image 的材料分别归属，不把原版训练方案自动当作新版方案。** 外部公开数据集属于研究候选，除非有明确来源，否则不认定为 Qwen 官方使用过的训练数据。

## 1. 版本与公开程度

| 对象 | 当前可用的一手资料 | 本次确认的开放范围 | 尚缺的材料 |
|---|---|---|---|
| Qwen-Image-2.1 | 官方博客、GitHub、HF/ModelScope 模型卡、配置、推理实现 | 权重、配置、使用示例；社区有针对 2.1 的 LoRA/蒸馏/训练适配 | 未找到官方完整原始训练数据及可复现全部预训练的配方 |
| Qwen-Image-2.1-Turbo | 官方模型卡与主仓库示例 | 官方 8 步生成/编辑权重及采样配置 | 完整蒸馏语料、教师采样与训练细节仍需查证 |
| Qwen-Image-3.0 | 官方发布博客及示例 | 本次确认到能力发布资料 | 本轮未在 Qwen 官方 HF 命名空间找到 3.0 权重；未确认专属技术报告、完整训练代码与数据集 |
| 2025 原版 Qwen-Image | Technical Report、官方代码与模型卡 | 架构、数据类型、训练阶段和评测介绍 | 原始大规模预训练数据不等同于已公开下载；也不能移植为新版事实 |

3.0 的官方文章接口日期为 2026-07-21，已有本地研究还记录了文章内部日期差异；2.1 官方发布日期为 2026-09-20。本文不按版本号推断发布日期或简单替代关系。

3.0 的“联网获取知识”按**官方展示链路能力**记录；是否由外部检索、提示增强或生成模型本身承担，留待查证。

## 2. Qwen-Image-2.1 针对的问题

以下来自官方博客和仓库。只有简短能力描述，具体技术解析留空。

| ID | 问题/研究对象 | 官方披露或展示 | 阅读入口 | 人工解析 |
|---|---|---|---|---|
| P21-01 | 图像模型参数规模、计算及部署负担 | 视觉生成部分 7B、32 层 Single-Stream DiT；7B 不包含整个系统全部组件 | S01、S03、S05 | 待填 |
| P21-02 | 多参考图下条件计算重复、推理成本高 | 混合粒度注意力、前缀 KV Cache；重点查看不同图数下表现 | S01、S05、S06 | 待填 |
| P21-03 | 文生图与编辑需要不同模型/流程 | 在同一模型中整合生成与编辑 | S01、S03、S05 | 待填 |
| P21-04 | 普通图像模型不能直接产出透明素材 | 原生 RGBA/透明背景生成，包括多元素透明图 | S01、S03 | 待填 |
| P21-05 | 编辑透明图时丢失透明背景或图层内容 | 透明主体表情、图层内文字编辑示例 | S01、S03 | 待填 |
| P21-06 | 从 RGB 照片提取可复用主体 | 输入 RGB，输出带 alpha 的主体素材 | S01、S03 | 待填 |
| P21-07 | 多主体、多商品、多部件参考难以结合 | 最多 10 张参考图；多人合照、穿搭、室内陈设示例 | S01、S03 | 待填 |
| P21-08 | 局部修改对象和区域表达不明确 | 圈选、涂抹、原图加独立 mask 输入 | S01、S03、S05 | 待填 |
| P21-09 | 人像编辑后身份特征漂移 | 官方声明增强面部特征保留 | S01、S03 | 待填 |
| P21-10 | 商品编辑后文字、纹理、形态变化 | 官方声明增强商品一致性 | S01、S03 | 待填 |
| P21-11 | 文字内容、字体与整体版式不协调 | 文字渲染与排版美学示例 | S01、S03 | 待填 |
| P21-12 | 人像光影、皮肤及局部细节缺少真实感 | 人物照明与纹理展示 | S01、S03 | 待填 |
| P21-13 | 通用编辑难以覆盖复杂任务 | 全景图、信息图、人物设定到分镜等示例 | S01、S03 | 待填 |
| P21-14 | 高质量生成/编辑需要较多去噪步 | 官方 Turbo 提供 8 步生成与编辑 | S04、S03 | 待填 |

补充研究入口：社区仍在研究纹理网格、曝光、视角控制、角色一致性、涂鸦插入、物体消除、少步退化等问题，见[专项优化案例总览](专项优化案例/README.md)。这些是社区问题/方案，不能反向认定为官方逐项承认的缺陷。

## 3. Qwen-Image-3.0 针对的问题

本节依据官方博客记录。没有公开实现证据的地方，不推断它沿用了 2.1 的架构、编码器或训练配方。

| ID | 问题/研究对象 | 官方披露或展示 | 阅读入口 | 人工解析 |
|---|---|---|---|---|
| P30-01 | 长指令承载不了复杂版面细节 | 最大 4.5k token 输入 | S02 | 待填 |
| P30-02 | 同一画布上多主题、多板块容易相互干扰 | 一次生成九宫格复杂信息图，示例描述约 3.7k token | S02，“内容丰实” | 待填 |
| P30-03 | 层层嵌套界面难以保持层级与空间关系 | VSCode → 聊天界面 → 微信 → 海报的嵌套示例 | S02，“内容丰实” | 待填 |
| P30-04 | 高密度页面中的小字号文字难以读清 | 声称支持 10px 小字；信息图示例 | S02，“细节真实” | 待填 |
| P30-05 | 数学公式、上下标、希腊字母及多行对齐易错 | 学术论文页面与 LaTeX 风格公式展示 | S02，“细节真实” | 待填 |
| P30-06 | 文字与纸张材质、印刷效果难以统一 | 报纸密集文字及纸张效果 | S02，“细节真实” | 待填 |
| P30-07 | 书页上的自然批注与原页面结合困难 | 红色手写批注、下划线、圈画、箭头与评语 | S02，“细节真实” | 待填 |
| P30-08 | 毛孔、发丝、其他物体微观纹理不自然 | 高细节人像与物体示例 | S02，“细节真实” | 待填 |
| P30-09 | 修复破损画作时笔触、风格与构图不一致 | 传统画作补全与修复示例 | S02，“细节真实” | 待填 |
| P30-10 | 多语言字形和语言渲染覆盖不足 | 声称支持 12 种语言，示例含日文、韩文、西班牙文 | S02，“知识厚实” | 待填 |
| P30-11 | 风格范围、字体与界面视觉知识不足 | 声称覆盖多种字体、100+ 艺术风格和多种 UI | S02，“知识厚实” | 待填 |
| P30-12 | 参考图与专业标签、细节视图、比例尺难以结合 | 基于昆虫照片生成专业信息图 | S02，“知识厚实” | 待填 |
| P30-13 | 图像内容缺少实时外部知识 | 联网天气图、特定形象创作示例；系统边界待查 | S02，“知识厚实” | 待填 |

后续需要单独核对：输入上限的计量口径、10px 对应的图像尺寸/缩放条件、12 种语言的完整名单、输出分辨率、多图/透明能力、接口与工具链职责。博客示例不是上述能力的统一通过率，也不证明生成的公式、知识标签和比例尺事实正确。

## 4. 训练、数据制作与评测：待研究问题清单

本节是**研究目录**。原版论文可提供背景，新版具体如何实现仍留待人工核实。

| ID | 技术/数据问题 | 应寻找的资料或证据 | 优先入口 | 人工解析 |
|---|---|---|---|---|
| T01 | 预训练图文数据来自哪里、覆盖哪些领域 | 数据来源、授权、领域比例、分辨率/语言分布 | S07；D01、D09、D10 | 待填 |
| T02 | 数据清洗与质量控制 | 去重、损坏图、低质量图、图文不匹配及异常样本的过滤依据 | S07；D01、D02 | 待填 |
| T03 | 图像 caption 如何准备 | 原始 caption、重新描述、专有名词和可见文字的保留 | S07；D01、D06 | 待填 |
| T04 | 中英文字、罕见字、数字与符号的数据覆盖 | 字库、语料、语言/字符频率、字体授权及组合覆盖 | S07；D05、D06、R01、R02 | 待填 |
| T05 | 简单字形到复杂版面的训练数据 | 字形图、自然场景文字、海报、PPT、文档/UI 样本 | S07；D05、D07、D08 | 待填 |
| T06 | 长文本、小字、公式与多区域排版数据 | 文本长度、字号、框位置、阅读顺序、公式/标注真值 | S02、S07；D07、D19、D20 | 待填 |
| T07 | RGB/RGBA 与透明边缘训练数据 | alpha 来源、前景背景、半透明、细边缘及重建样本 | S01、S05；D11、R05 | 待填 |
| T08 | 图像编辑三元组如何制作 | 原图、指令、目标图的关系；哪些部分允许改变 | D01—D04 | 待填 |
| T09 | mask、圈选、涂抹等交互数据 | 标记图与干净原图、mask 含义、目标区域及背景真值 | S01；D03、D14、D22 | 待填 |
| T10 | 人像/商品一致性数据 | 同身份/同 SKU 的多状态、多环境、多视图组及元数据 | S01；D12、D13 | 待填 |
| T11 | 多参考图的组织与绑定 | 每张参考图角色、顺序、目标图、跨图对应关系 | S01、S05；D12、D13 | 待填 |
| T12 | 分镜、场景推进和连续编辑数据 | 帧对、镜头指令、角色/场景组、片段来源 | D15；专项案例 09 | 待填 |
| T13 | 风格、纹理、曝光和修复数据 | 源图/目标图是否配对、风格标签、局部细节与退化类型 | 专项案例 01—05；R04 | 待填 |
| T14 | SFT、偏好学习与强化学习数据 | 优选/劣选、平局、全不满意、奖励维度及标注可靠性 | S07、S09；D16、D17 | 待填 |
| T15 | 少步蒸馏数据 | 教师/学生版本、提示词、采样轨迹、噪声节点及任务覆盖 | S04、S09；专项案例 11—15 | 待填 |
| T16 | 多分辨率、多宽高比与课程数据 | 各训练阶段的数据范围、采样配比和分辨率分布 | S07；各训练项目配置 | 待填 |
| T17 | 训练/验证/测试如何划分 | 去重单位、同人物/商品/片段的分组规则及泄漏记录 | D03、D13—D15、D18—D21 | 待填 |
| T18 | 评测数据是否对应真实技术目标 | 文字、构图、身份、背景、透明、空间关系的独立测试 | D18—D21；S12 | 待填 |
| T19 | 完整权重、LoRA、训练代码与训练数据能否对应 | 基座 commit、训练配置、实际样本范围、checkpoint 与导出记录 | S03—S06、S08—S10 | 待填 |
| T20 | 3.0 的训练改进是否有独立证据 | 专属论文、消融、数据披露、实现代码；目前缺口较大 | S02、S11 | 待填 |

## 5. 公开数据集目录

**用途标签：**“训练候选”可用于研究训练数据；“原料”需要额外加工才可能构成目标任务；“偏好”用于比较/奖励研究；“评测”应保留测试用途。“公开访问”不代表所有原始图片和派生用途都具有相同许可。

### 5.1 通用生成与指令编辑

| ID | 数据与 URL | 基本介绍、公开形态 | 适合研究的问题 | 许可/注意 |
|---|---|---|---|---|
| D01 | [OpenGPT-4o-Image](https://huggingface.co/datasets/WINDop/OpenGPT-4o-Image) | 约 8 万条，文生图/编辑各约 4 万；11 个领域、51 个子任务；提供图像压缩包、生成与编辑标注 | 训练候选；复杂指令、文字、风格、科学图示、编辑配对制作 | 页面 Apache-2.0；GPT-4o 合成；不是 Qwen 官方原始训练集 |
| D02 | [OmniEdit-Filtered-1.2M](https://huggingface.co/datasets/TIGER-Lab/OmniEdit-Filtered-1.2M) | train 1,202,797 条，dev 700 条；源图、编辑图、指令列表及质量评分；Parquet | 训练候选；多种编辑任务与样本筛选 | 页面 MIT；规模大，优先查看字段与子集，不必先全量下载 |
| D03 | [MagicBrush](https://huggingface.co/datasets/osunlp/MagicBrush) | 人工标注编辑；train 8,807、dev 528、test 1,053 个编辑轮次；含输入图、mask、指令、目标图、轮次 | 训练/评测分开；单轮、多轮、有 mask/无 mask 编辑 | CC BY 4.0；编辑轮数不等于独立原图数 |
| D04 | [InstructPix2Pix CLIP-filtered](https://huggingface.co/datasets/timbrooks/instructpix2pix-clip-filtered) | 313,010 条；原始描述/图、编辑指令、编辑后描述/图 | 训练候选；合成编辑三元组 | 模型卡指向自定义许可；需查看[项目](https://github.com/timothybrooks/instruct-pix2pix)；不是高精度保真保证 |

补充方法来源：D01 的[数据构建项目](https://github.com/NROwind/OpenGPT-4o-Image)、D02 的[项目页](https://tiger-ai-lab.github.io/OmniEdit/)、D03 的[项目仓库](https://github.com/OSU-NLP-Group/MagicBrush)。这里记录入口，制作方法由后续人工解析。

### 5.2 文字、文档、UI 与一般视觉原料

| ID | 数据与 URL | 基本介绍、公开形态 | 适合研究的问题 | 许可/注意 |
|---|---|---|---|---|
| D05 | [AnyWord-3M](https://modelscope.cn/datasets/iic/AnyWord-3M/summary) | AnyText 公开的大规模文字图像数据，约 300 万规模；下载与组织说明见[项目](https://github.com/tyxsspa/AnyText) | 训练候选/原料；场景文字、字形、位置与多语言覆盖 | ModelScope 页面 Apache License 2.0；原图来源仍需核对 |
| D06 | [TextCaps 官方](https://textvqa.org/textcaps/)；[HF 入口](https://huggingface.co/datasets/HuggingFaceM4/TextCaps) | 真实场景图像与需要读取图中文字才能理解的描述 | 原料；OCR 关联 caption、图文信息一致性 | HF 标签 CC BY 4.0；不是现成“输入图→生成目标图”编辑集 |
| D07 | [DocLayNet](https://huggingface.co/datasets/docling-project/DocLayNet)；[官方项目](https://github.com/DS4SD/DocLayNet) | 80,863 页，11 类版面框标注，来自 6 类文档 | 原料；页面分区、标题/正文/表格/图像的布局研究 | 数据许可 CDLA-Permissive-1.0；主要用于文档理解，转生成数据需另设计目标 |
| D08 | [WebSight](https://huggingface.co/datasets/HuggingFaceM4/WebSight) | 合成网页代码与截图；v0.2 为 1,922,671 条，v0.1 为 822,987 条 | 原料；网页/UI 图像、结构化代码与视觉布局对应 | CC BY 4.0；v0.2 含真实图片，素材来源另查；原生任务偏截图到代码 |
| D09 | [COCO 下载](https://cocodataset.org/#download) | 实景图像、caption、实例分割、关键点等，按年度版本下载 | 原料；通用图文、对象、mask、编辑样本来源 | 标注与原图许可分别核对；不是所有任务都有配对编辑结果 |
| D10 | [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) | 大规模真实图像及类别、框、实例分割等多种标注 | 原料；对象插入/消除、形状与场景数据 | 原图及标注许可不同；需要保留逐图来源/署名信息 |
| D11 | [DIS5K / DIS 官方项目](https://github.com/xuebinqin/DIS) | 高质量前景/背景二分割数据，项目提供 DIS5K 下载入口及掩码 | 原料；抠图边界、细结构、前景选择 | 数据有独立 Terms of Use；二值 mask 不等于真实半透明 alpha；本次仓库仍注明完整 DIS V2 未发布 |

### 5.3 视角、角色、涂鸦与分镜专项数据

| ID | 数据与 URL | 基本介绍、公开形态 | 适合研究的问题 | 许可/注意 |
|---|---|---|---|---|
| D12 | [Dome-Objaverse](https://huggingface.co/datasets/zeyuanyin/Dome-Objaverse) | 83,296 个 Objaverse 物体，每个 48 个视角；相机半球面渲染 | 原料；同物体多视角、视角标签、相机控制配对 | 渲染数据标 CC BY 4.0，源 3D 资产许可仍须逐项保留 |
| D13 | [qwen21-multiple-angles-train-v2](https://huggingface.co/datasets/akhaliq/qwen21-multiple-angles-train-v2) | 仓库 16,670 对，18 个 Parquet 分片；输入 PNG、目标 PNG、caption、来源 | 训练候选；直接研究 2.1 视角 LoRA 配对 | 已发布 v2 LoRA 实际训练 13,328 对；另 3,342 对真实背景补充不等于已用于该权重；分来源许可 |
| D14 | [doodle-in-pairs](https://huggingface.co/datasets/ML-Intern-lab/doodle-in-pairs) | 对应 Doodle-in LoRA；模型卡报告 6,042 对；含制作脚本、样本与评测输出 | 训练候选；涂鸦标记、物体插入、背景保留 | 数据仓库缺完整 README/许可标签；来源和署名需结合[模型卡](https://huggingface.co/ML-Intern-lab/Qwen-Image-2.1-doodle-in-LoRA)核查 |
| D15 | [qwen21-next-scene-train](https://huggingface.co/datasets/akhaliq/qwen21-next-scene-train)；[原始帧对](https://huggingface.co/datasets/akhaliq/qwen21-next-scene-pairs-raw) | 模型卡报告 1,144 对；两部 Blender 开放电影的场景推进帧对与导演式描述 | 训练候选；下一镜头、场景推进、连续编辑 | 数据仓库卡片不完整；作品来源和署名见[模型卡](https://huggingface.co/akhaliq/Qwen-Image-2.1-Next-Scene-LoRA) |

### 5.4 人类偏好与奖励数据

| ID | 数据与 URL | 基本介绍、公开形态 | 适合研究的问题 | 许可/注意 |
|---|---|---|---|---|
| D16 | [ImageRewardDB](https://huggingface.co/datasets/zai-org/ImageRewardDB) | 作者描述约 13.7 万对专家比较，包含提示词及生成结果的偏好信息 | 偏好；奖励模型、图文对齐与审美选择 | 页面 Apache-2.0；图片源于 DiffusionDB，须区分元数据/原图条款 |
| D17 | [Pick-a-Pic v1](https://huggingface.co/datasets/pickapic-anonymous/pickapic_v1) | 用户对两张生成图的比较；train 583,747 条，含 caption、两图、偏好标签等 | 偏好；成对选择、偏好学习和数据划分 | 本次卡片许可信息缺失；不以其他镜像的标签代替；未将访问失败的 v2 地址作为已验证入口 |

### 5.5 测试集与训练流程样例

| ID | 数据与 URL | 基本介绍、公开形态 | 适合研究的问题 | 许可/注意 |
|---|---|---|---|---|
| D18 | [Qwen-Image-Bench / HF](https://huggingface.co/datasets/Qwen/Qwen-Image-Bench)；[ModelScope](https://www.modelscope.cn/datasets/Qwen/Qwen-Image-Bench) | 1,000 条专家双语提示；多维图像质量评测；另有评分模型 | **评测**；质量、美学、创意、现实知识与细分能力 | 页面 Apache-2.0；数据集与同名评分模型是不同资源；不是 Qwen 预训练集 |
| D19 | [LongText-Bench](https://huggingface.co/datasets/X-Omni/LongText-Bench) | 长文本渲染，含中英文提示；本次核验英文/中文 JSONL 各 160 行 | **评测**；长文、标签、海报、幻灯等文本任务 | Apache-2.0；模型卡写“160 prompts”，引用时注明语言文件口径，不写成 320 个无关任务 |
| D20 | [AnyText-benchmark](https://modelscope.cn/datasets/iic/AnyText-benchmark/summary) | 场景文字生成/编辑评测；下载和中英子集说明见 AnyText 项目 | **评测**；文字内容、位置与图像质量 | 页面 Apache License 2.0；与 D05 的训练数据不同 |
| D21 | [GEdit-Bench](https://huggingface.co/datasets/stepfun-ai/GEdit-Bench) | Step1X-Edit 发布的通用图像编辑基准；Arrow 数据文件 | **评测**；真实使用导向的编辑任务 | 页面 MIT；不能混用名称相近的候选图库、v2 或训练镜像 |
| D22 | [LightX2V_train_data_examples](https://github.com/ModelTC/LightX2V_train_data_examples) | `dataset_v1` 19 条训练/4 条验证；`dataset_edit` 20 条训练/2 条验证；另有视频样例 | **流程样例**；学习字段、加载器和最小跑通 | 未见明确数据许可；不是完整训练语料，不能据此学习通用能力 |

## 6. 数据制作工具与工程入口

这些是后续解析数据制作时可阅读的代码/工具入口，**本节不提供制作步骤**。工具开源许可不自动覆盖使用者输入的字体、图片和文档。

| ID | 入口 | 基本用途 | 待人工核对 |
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

本表与前文 S 编号对应。后续引用训练结论时，应记录版本与具体文件/段落，不只留下仓库首页。

| ID | 信息源与 URL | 可查什么 | 使用边界 |
|---|---|---|---|
| S01 | [2.1 官方博客](https://qwen.ai/blog?id=qwen-image-2.1) | 发布目标、结构关键词、生成/编辑/RGBA/多参考图示例 | 一手能力声明；样例不等于系统成功率 |
| S02 | [3.0 官方博客](https://qwen.ai/blog?id=qwen-image-3.0) | 长指令、小字、公式、纹理、多语言、知识及联网示例 | 主要是发布内容，未据此确认完整实现/训练配方 |
| S03 | [2.1 GitHub](https://github.com/QwenLM/Qwen-Image-2.1)；[HF](https://huggingface.co/Qwen/Qwen-Image-2.1)；[ModelScope](https://modelscope.cn/models/Qwen/Qwen-Image-2.1) | 权重、使用方式、版本、许可及接口入口 | 基座与整个系统参数分开记录 |
| S04 | [2.1-Turbo 官方权重](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) | 官方八步版本、推荐采样配置 | 与社区四步/六步适配器不同 |
| S05 | [模型索引](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/model_index.json)；[主干配置](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/transformer/config.json)；[VAE 配置](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/vae/config.json) | 组件、形状、通道与结构参数 | 主分支可变化；参数应与使用权重匹配 |
| S06 | [Diffusers 2.1 主干固定提交](https://github.com/huggingface/diffusers/blob/aa974d5c837e748b8b75ed6192088db3910c489e/src/diffusers/models/transformers/transformer_qwenimage21.py)；[Diffusers](https://github.com/huggingface/diffusers) | 结构、条件组织、注意力、缓存与加载 | 推理代码不等于从零预训练代码 |
| S07 | [Qwen-Image Technical Report，2025](https://arxiv.org/abs/2508.02324)；[本地 PDF](<Qwen-Image Technical Report.pdf>)；[原版仓库](https://github.com/QwenLM/Qwen-Image) | 原版架构、数据制作、训练阶段、后训练与评测背景 | 原版专属事实，不移写为 2.1/3.0 的已知方案 |
| S08 | [AI-Toolkit](https://github.com/ostris/ai-toolkit) | 社区 2.1 LoRA 案例使用的训练框架；检索 `qwen_image_2` | 必须核对任务条件、版本与对应案例配置 |
| S09 | [LightX2V train](https://github.com/ModelTC/LightX2V/tree/main/lightx2v_train)；[RL](https://github.com/ModelTC/LightX2V/tree/main/lightx2v_rl) | 训练、LoRA、蒸馏、强化学习配置与数据入口 | 支持某数据集不证明发布权重用了该数据集 |
| S10 | [用户给出的 Diffusers 分支](https://github.com/naykun/diffusers/tree/qwen-image-2.1-upstream)；[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) | 新模型适配或 Qwen 系列训练的扩展研究入口 | 分支存在不等于完整训练实现；DiffSynth 具体 2.1 支持需按版本核验 |
| S11 | [Qwen 官方 HF 模型目录](https://huggingface.co/Qwen)；[GitHub 组织](https://github.com/QwenLM) | 继续追踪 3.0 权重、论文与代码是否发布 | 本次搜索未找到不能解释为未来不会开放 |
| S12 | [Qwen-Image-Bench 项目](https://github.com/QwenLM/Qwen-Image-Bench)；[论文](https://arxiv.org/abs/2605.28091) | 多维评测框架、评分模型与题目 | 评分模型权重、其训练数据、公开测试题是三个不同对象 |
| S13 | [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun) | PAI 的 ControlNet/少步适配相关实现 | ControlNet、LoRA 与全模型文件需分别识别 |
| S14 | [2.1 prompt_rewrite](https://github.com/QwenLM/Qwen-Image-2.1/tree/main/prompt_rewrite)；[本地副本](Qwen-Image-2.1/prompt_rewrite/README.md) | 文生图与编辑指令增强、系统提示、输入示例 | 提示增强链路与生成模型训练不是一回事 |

## 8. 逐项解析填写模板

将下列模板复制到某个 P21/P30/T 条目下即可。这里只留问题和证据位置，不预填具体解决方式。

```text
条目编号：
问题的严格定义：
原始输入/失败例：
官方声明与原文位置：
相关模型、代码版本：
相关数据集/样本字段：
数据来源、制作与筛选：
训练目标与实现：
证据、对照与未解决部分：
自己的理解：
需要继续核实：
```

## 9. 资料留存与阅读顺序

建议先读 **S01/S02 → 本文 P21/P30 表 → S07 的数据章节 → T01—T20 → 对应 D 数据集 → 对应代码**。先确定问题和公开程度，再填写原理，避免从某篇旧教程反推新版实现。

此前生成的[早期综合草稿](Qwen-Image_技术拆解与六项能力落地.md)尚未人工审校，仅作备查，不代表本索引中的技术问题已完成解析。[专项优化案例](专项优化案例/README.md)单独保留；本索引的“人工解析”继续由作者逐项填写。

本次官方文章正文、接口返回、已核验的数据卡与元数据保存在 [技术资料索引来源](技术资料索引来源/manifest.json)。其中 `datasets_metadata.json` 记录了仓库 commit 和检索结果；没有完整卡片的专项集，其介绍回溯到对应模型卡。未下载大规模训练数据、未训练、未执行图像生成。
