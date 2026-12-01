# Seedream 5.5 技术系列

20篇独立文章，从公开能力与历史机制出发，建立覆盖生成、编辑、RGBA、数据训练、推理成本与交付的候选方案。

2026-12-01修订：重写第三章（S02）的图像压缩与重建解释，各章补充模型结构、输入输出、张量、关键代码和数据组织，均以五条“本章要点”收束。新增六组公开实际插图，分别说明文字训练数据、重建、编辑对、多轮链、偏好对和图层；独立读本现为82页。

**[阅读独立PDF](../../Seedream55.pdf) · [完整AIGC书稿](../../StabelDiffusion.pdf) · [研究来源](../../research/seedream55/sources.json)**

本文中的 Seedream 内部连接均按证据区分；Qwen 的层数与图像编解码器规格只属于公开替代实例。没有运行模型或训练，也没有把候选设计写成官方架构。

## 按问题阅读

| 编号 | 文章 | 定位 |
|---|---|---|
| S00 | [公开能力、历史演进与证据边界](s00-evidence.md) | 公开依据与阅读起点 |
| S01 | [先看完整系统：条件、目标与交付](s01-system.md) | 候选系统设计 |
| S02 | [图像VAE：压缩、细字与RGBA表示](s02-vae.md) | 基础方法与公开替代规格 |
| S03 | [文字与图像怎样成为条件](s03-conditions.md) | 基础机制与候选接口 |
| S04 | [MMDiT、位置编码与多图边界](s04-mmdit.md) | 数学机制与源码对照 |
| S05 | [流匹配、条件目标与采样方向](s05-flow.md) | 数学推导与参数化约定 |
| S06 | [多参考、多主体与多图输出](s06-references.md) | 候选条件协议 |
| S07 | [局部编辑：四类mask与保持保证](s07-local-edit.md) | 数学机制与候选交付规则 |
| S08 | [百轮编辑：累积误差、锚点与版本状态](s08-multiturn.md) | 候选状态设计与评价方法 |
| S09 | [原生RGBA：透明度、合成与训练歧义](s09-rgba.md) | 数学机制与公开方法类比 |
| S10 | [从透明素材到可编辑图层](s10-layers.md) | 公开方法与候选扩展 |
| S11 | [小字、汉字与版式的联合生成](s11-typography.md) | 数据机制与候选设计 |
| S12 | [真实感、材质与奖励目标](s12-realism.md) | 机制分析与评价设计 |
| S13 | [数据生产：配对、透明图层与隔离](s13-data.md) | 历史机制与候选数据协议 |
| S14 | [增量训练课程与参数更新](s14-training.md) | 候选实施配方，尚未训练 |
| S15 | [偏好优化、蒸馏与端到端加速](s15-posttraining.md) | 历史方法与候选优化顺序 |
| S16 | [公开工程路线与最小机制代码](s16-engineering.md) | 固定源码阅读，未运行模型 |
| S17 | [Token、显存、推理与交付成本](s17-resources.md) | 算术示例，非GPU实测或报价 |
| S18 | [如何验证编辑、透明度与百轮稳定](s18-evaluation.md) | 候选评估与业务验收 |
| S19 | [Seedream5.5完整候选方案与投入选择](s19-plan.md) | 完整候选设计，效果待验证 |

## 编辑与编译

Markdown是本系列正文的编辑源。每篇重新定义主要符号，source_ids将结论连接到固定论文、官方网页与代码。研究定位和支持范围在research/seedream55中维护。

在仓库根目录运行：

~~~powershell
python scripts/build_seedream.py
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_books.ps1 -Target seedream
~~~

第一步将Markdown转换为chapters/seedream中的TeX；第二步构建原生矢量图并编译PDF。已经提交的TeX可直接编译，不需要重新转换。完整书稿使用 -Target full。

## 本版核查

2026-11-30重新读取Seedream5.5官方发布与产品页，阅读固定论文，并固定Qwen官方仓库与Diffusers源码revision。2026-12-01增加SEED-Data-Edit、ImgEdit和Pico-Banana的数据论文出处。四张机制图由本文绘制，另有六组实际论文插图，分别注明数据样例、重建对照或模型分层结果。出处与裁切记录见research/seedream55/real-examples.json，未下载完整数据集。
