# 来源、版本与事实边界

资料整理日期：2026-12-11，Asia/Shanghai。最初检索发生在 2026-12-10/11；本次归档根据已取得的仓库 commit 重新读取模型卡。没有下载完整模型或训练图片。

## 本地材料

- [manifest.json](manifest.json)：23 个模型的仓库、commit、模型卡地址、内容 SHA256、基座、许可标签及最后修改时间。
- `model-cards/*.md`：对应 commit 的原始模型卡，保留作者措辞。
- `model-cards/*.json`：检索取得的 Hugging Face 仓库元数据，包括文件列表。
- [Qwen-Image-2.1-LICENSE.txt](Qwen-Image-2.1-LICENSE.txt)：工作区已有官方仓库的许可副本。
- [modelscope_verified.json](modelscope_verified.json)：本次定点核验的 ModelScope 仓库元数据。

第三方模型卡和元数据仅作研究出处保存，其内容版权归原作者。模型卡包含示例图的外链，不代表图像已下载或可任意再利用。

## 证据怎么引用

案例正文里的训练参数与效果数字若没有特别说明，均来自所链接的模型卡，属于作者披露/作者评测。本次未独立复现、未测性能、未做人类盲评。

Hugging Face 当前页面可能变化。需要审查某一句时，优先查看本地快照和 manifest 中固定 commit 的链接。仓库元数据与模型卡为近时刻分别获取，不能据此证明后来上传的未说明文件具有与原示例相同的用法。

ModelScope 本次核验了三个具体地址：

| 项目 | 链接 |
|---|---|
| Lightning v2-RL | https://modelscope.cn/models/lightx2v/Qwen-Image-2.1-Lightning-v2-RL |
| PAI Fun-Acc | https://modelscope.cn/models/PAI/Qwen-Image-2.1-Fun-Acc-LoRAs |
| PAI ControlNet-Union | https://modelscope.cn/models/PAI/Qwen-Image-2.1-Fun-Controlnet-Union |

核验表示该仓库 API 返回成功及对应名称，不代表两站所有文件、版本和许可始终完全同步。没有进行 ModelScope 全站穷尽搜索。

## 商用条件来自哪里

基座公开许可第 2 条明确授权非商业研究/评估用途，商业用途需另行许可。这是实际读到的约束，不是对图像技术的泛化风险提醒。

部分 LoRA 的元数据写 `apache-2.0`，但不能覆盖运行其所需的基座约束。训练图片的授权、派生处理和模型权重的授权也应分别确认。本文提供技术/产品实验设计，并不认定这些候选已取得商业部署授权。

## 未公开就记为未公开

训练样本数不等于提供样本下载；某训练框架支持某数据集，不等于发布权重用了该数据集；发布完整 Transformer 不等于原作者全参数训练了所有系统组件；网页展示效果不等于提供可重复运行的工程。

因此本案例集没有给未披露项目补写数据量、训练成本、准确率或业务增长数字，也没有把任何案例写成作者/用户实际参与过的项目履历。
