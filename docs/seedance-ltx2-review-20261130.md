# Seedance 2.5 猜测解析与 LTX-2 源码对照

审阅日期：2026-11-30。范围为 `chapters/seedance/` 的候选架构、训练和资源章节，以及 `figures/seedance-network-*.tex`。下文保留修改前的发现和当时行号；后续 v0.7 已按这些发现修改正文与图源，处理结果见文末。

对照了两个源码版本：本地 `tools/LTX-2` 的 `c3a7efb18256cba2d76cc32f5b47811d7c9ad642`，以及书稿固定的原系列版本 `bd92a5f408eb8c99f8c05e9fe2fcaaec8b56b638`。历史文件通过本地 `git show` 读取，没有用当前版本的变化反判历史描述。本次不核验 Seedance 产品网页，不下载权重，不做模型训练或效果测试。

整体判断：候选方案的大框架可以成立，书稿也已明确区分 Seedance 猜测与 LTX 替代实现。主要问题在两套计算图之间的迁移、精修阶段接口，以及若干预算和行文细节。下面区分确定的文字/算术问题与需要补齐的设计契约。

## 1. P1：MMDiT 的动态文本流还没有纳入因果续写约束

位置：`figures/seedance-network-02-dual-mmdit.tex:32`、`figures/seedance-network-05-inference.tex:47`，以及 `chapters/seedance/m24.tex:41`。

图版 2 中，文本产生 query，读取媒体，并将更新后的文本状态传给后续块。图版 5 继续使用这套 Dual-MMDiT 网络讨论因果续写。但 M24 的具体 mask 协议主要写了视频 self、音频 self、视频读音频、音频读视频四类调用。这个四类协议用于静态文本条件的 LTX 路线有依据；直接迁到图版 2 的动态文本流还不充分。

若文本 query 能读当前带噪块，而历史媒体下一层又能读更新后的文本，就存在：

`当前带噪媒体 → 文本隐藏状态 → 下一层历史媒体 → 历史 K/V`

此时即使媒体之间全部满足块因果 mask，历史特征仍依赖当前噪声；它既不满足所声明的因果关系，也不能精确缓存。

LTX 原系列的 `BasicAVTransformerBlock` 使用媒体 query 读取固定 `context`，没有将媒体信息写回文本序列，因此没有这条动态文本回传路径。不能把它的缓存证明直接用于上述 MMDiT。

建议：为图版 5 单独说明文本处理。可选择冻结为只读文本条件，或为每块维护满足相同可见性约束的文本状态；无论哪种，都要约束文本读媒体、媒体读文本和文本之间的传播。M24 的四类协议应注明只覆盖 LTX 替代图，不能单独证明整个 Dual-MMDiT 因果。

验证：构造了一个无依赖、两层标量 attention 反例。仅改变未来媒体，未约束的共享文本使历史输出从 3.34793078 变为 3.62733614；限制文本不得读取未来后，两个输出均为 3.33148113。这只验证依赖漏洞，不代表实际模型效果。

## 2. P2：501MB 是投影前特征缓存，不是完整残差缓存

位置：`chapters/seedance/m21.tex:101`、`chapters/seedance/m26.tex:68`、`chapters/seedance/m27.tex:368`。

M21 规定每处将 512 维条件投影到 4096 维再加回视频流。M26 按 512 维得到约 501MB，这个计算本身正确；但 M27 将其概括为“源条件的12处缓存”，相邻文字又在讨论源残差缓存，容易让人以为已经缓存了可直接相加的最终残差。

对于 40,768 个视频 token、BF16、12 处：

| 缓存对象 | 公式 | 存储量 |
|---|---|---:|
| 投影前条件特征 | `40768 × 512 × 2 × 12` | 500.96MB |
| 投影后视频残差 | `40768 × 4096 × 2 × 12` | 4007.66MB，约 3.73GiB |

建议明确两种实现：缓存 512 维特征，每个去噪步重做输出投影；或者缓存 4096 维残差，多占约 3.51GB。不要同时采用前者的存储预算和后者的投影复用收益。

## 3. P2：交付音频长度与原生分配器差一个 token，需要补适配步骤

位置：`chapters/seedance/m19.tex:78`、`chapters/seedance/m26.tex:21`。

书稿选择内部 721 帧、最终裁到 720 帧，声音严格 30 秒、约 750 个 token。这是可以采用的新策略，但不等于原生 pipeline 会自动执行它。

固定版本的 `AudioLatentShape.from_video_pixel_shape()` 使用 `frames / fps` 计算音频时长，`helpers.py` 的音频初始化调用了它。因此直接传入 721 帧、24fps，得到的是约 30.041667 秒，按原生规则分配 751 个音频 token。

| 交付目标 | 内部视频帧 | 原生音频分配 | 文稿选择 |
|---|---:|---:|---:|
| 8秒 | 193 | 201 token | 200 token |
| 16秒 | 385 | 401 token | 400 token |
| 30秒 | 721 | 751 token | 750 token |

建议在采样规格中固定一种：原生生成 751 token 后按共同媒体时间裁切波形；或者显式给音频分配器传入交付时长、生成 750 token，并验证末段跨模态坐标。当前写法缺少这一步，实现者照用原生分配器会得到另一套边界。

## 4. P2：精修档位尚缺新增条件与音频状态的传递契约

位置：`chapters/seedance/m26.tex:94`、`:98`、`:100`。

文稿已正确提醒原蒸馏权重没有训练过新接口，但“精修交付”仍写成“原系列配套 latent upscaler＋相应精修采样”，没有把这个提醒落实成可执行的阶段定义。

固定版本的 `ti2vid_two_stages.py` 会建立第二阶段 Transformer，加载蒸馏 LoRA，使用专用 sigma 序列，在更高分辨率重新处理图像条件，并将第一阶段音频作为第二阶段初值再次加噪。这个流程并不会自动携带本文新增的参考 reader、源塔、主体/时间绑定、编辑 mask 或固定音频策略。

建议补一张阶段传递表，写清：第二阶段使用哪些新增权重，源/结构条件怎样按高分辨率重新对齐，mask 如何映射，参考支路是否仍启用，音频保持还是重新生成。未完成相应适配训练时，应把带新插件的精修列为待验证功能，而不是仅凭“配套 upscaler”视为接通。最终合成能保护外区和原音轨，但不能补回精修时已丢失的目标区身份/结构约束。

## 5. P2：分镜文本有任务定义，缺少明确的注意力路由

位置：`chapters/seedance/m20.tex:173`、`chapters/seedance/m24.tex:21`、`chapters/seedance/m21.tex:35`。

文稿将文本拆成 global 与 shot 局部事件，也为参考定义了镜头/时间可见性；但原生文本路径如何限制“哪个媒体 query 读取哪个 shot caption”尚未落到接口。

原系列 LTX 的文本条件是视频/音频两套独立 connector 输出，随后各自经过投影并用于文本 cross-attention。给 caption 加镜头标签、拼成一个长 context，并不自动产生按镜头限制的读取关系。

建议定义 `text_token → shot/interval` 映射，并给视频、音频分别构造按 query 的文本可见性或偏置；或者明确先采用全局可读的文本，并把镜头归属交给训练学习。前者还需要写入 mask 形状、padding、CFG 条件和因果历史依赖。这里是接口未闭合，不是证明全局文本方案一定不能生成多镜头。

## 6. P3：MMDiT 段落将 FFN 写到了拼接之前，与后文和图不一致

位置：`chapters/seedance/m03.tex:25`。

原句：“视觉与文本各自先经过归一化、QKV投影和前馈网络，随后沿token维拼接”。但紧接着拼的是 Q/K/V，`:39` 又写输出拆回后经过前馈网络；图版 2 也画成 attention → 输出投影/残差 → Norm → FFN/残差。

建议改为：“视觉与文本各自归一化并投影 Q/K/V，再沿 token 维拼接；联合注意力的输出拆回各流后，分别进行输出投影、残差和前馈更新。”

## 两套主干的差异：应保留区分，不能直接判错

| 项目 | 图版中的 Seedance 候选 | LTX 原系列实现 |
|---|---|---|
| 文本交互 | 文本与媒体联合 self-attention，文本隐藏状态更新 | 媒体 self-attention 后读取独立文本 context，文本不被媒体写回 |
| 视频注意力 | 空间 MMDiT 与视觉时间/窗口时空层 | 展平的时空 token 参与原生视频 self-attention |
| AV 与 FFN 的顺序 | 图版中各流 FFN、视频时间层后做 AV 交换 | 流内 self → 文本 cross → 双向 AV cross → FFN |
| codec | 沿 Seedance 历史资料提出的候选 | 原系列 encoder 返回归一化的后验均值；decoder 默认允许未来 latent 依赖 |

这些不同不构成对 Seedance 猜测的反证。`architecture.tex:20`、`:72` 已声明图与 LTX 不逐层相同，应保留这一说明；后续涉及缓存、训练和性能的推导也要注明属于哪一套图。

未发现明显冲突的部分：原系列 48 块、4096/2048 隐藏宽度与 128 维输入输出的接口描述；双向 AV 交换读取更新前状态；共同物理时间；缺音轨与静音区分；冻结主干仍需反传；零门控与非零投影初始化；普通联合扩散不能直接精确复用历史 KV。M25 关于历史训练 sampler 的长度 shift 外推，公式和数值也与固定源码一致。注意原推理示例调用 scheduler 时没有传入 latent，不能进一步推成“原生推理也一定按 40,768 token 使用同一外推 shift”。

## 固定源码依据

以下均为书稿使用的 `bd92a5f408eb8c99f8c05e9fe2fcaaec8b56b638`：

- [Transformer 块](https://github.com/Lightricks/LTX-2/blob/bd92a5f408eb8c99f8c05e9fe2fcaaec8b56b638/packages/ltx-core/src/ltx_core/model/transformer/transformer.py#L183)：AV 交换从交换前的归一化状态计算，FFN 在交换之后。
- [时间、context 与位置预处理](https://github.com/Lightricks/LTX-2/blob/bd92a5f408eb8c99f8c05e9fe2fcaaec8b56b638/packages/ltx-core/src/ltx_core/model/transformer/transformer_args.py#L73)：context 投影与 mask，以及各模态的噪声调制。
- [独立音视频文本连接器](https://github.com/Lightricks/LTX-2/blob/bd92a5f408eb8c99f8c05e9fe2fcaaec8b56b638/packages/ltx-core/src/ltx_core/text_encoders/gemma/encoders/av_encoder.py#L48)。
- [音频长度分配](https://github.com/Lightricks/LTX-2/blob/bd92a5f408eb8c99f8c05e9fe2fcaaec8b56b638/packages/ltx-core/src/ltx_core/types.py#L120)及[音频初始化调用](https://github.com/Lightricks/LTX-2/blob/bd92a5f408eb8c99f8c05e9fe2fcaaec8b56b638/packages/ltx-pipelines/src/ltx_pipelines/utils/helpers.py#L255)。
- [两阶段精修](https://github.com/Lightricks/LTX-2/blob/bd92a5f408eb8c99f8c05e9fe2fcaaec8b56b638/packages/ltx-pipelines/src/ltx_pipelines/ti2vid_two_stages.py#L171)。
- [训练 timestep sampler](https://github.com/Lightricks/LTX-2/blob/bd92a5f408eb8c99f8c05e9fe2fcaaec8b56b638/packages/ltx-trainer/src/ltx_trainer/timestep_samplers.py#L89)及[推理 scheduler 调用](https://github.com/Lightricks/LTX-2/blob/bd92a5f408eb8c99f8c05e9fe2fcaaec8b56b638/packages/ltx-pipelines/src/ltx_pipelines/ti2vid_one_stage.py#L104)。

## v0.7 处理结果

- M24 与图版5按时间块保存两分支各自的动态文本状态；全部文本/媒体交互服从块因果关系，增加历史文本 K/V。LTX 的只读文本图与 MMDiT 图分别说明。
- M21 定义独立 global/shot 文本编码、两套 connector、段归属、逐 query 读取偏置及 CFG 传递。
- M19/M26/M27 统一采用原生内部时长分配，8/16/30秒分别生成201/401/751个音频token，再统一裁切到交付时长。
- M21/M26/M27 明确首版缓存512维条件特征、每步重做输出投影；缓存4096维最终残差的预算另列4.01GB。
- M26 增加精修阶段传递表，覆盖新权重、源/结构重编码、参考与文本路由、音频状态和最终合成；带新插件的精修标为待适配验证。
- M03 修正 FFN 顺序，M25 补充训练 sampler 与推理 scheduler 调用方式的区别；架构导读、数学导读、训练章及最终方案同步说明。

本次修改补齐纸面协议，未增加模型效果或训练收敛的实测结论。
