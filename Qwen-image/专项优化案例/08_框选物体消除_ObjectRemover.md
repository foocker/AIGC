# 08｜框选物体消除：Object-Remover Bbox

对象：[Bbox Preview](https://huggingface.co/prithivMLmods/Qwen-Image-2.1-Object-Remover-Bbox-Preview)、[Bbox Turbo](https://huggingface.co/prithivMLmods/Qwen-Image-2.1-Object-Remover-Bbox-turbo)。用红色框/标记指定要消除的对象，同时补全背景。

## 业务问题

用户想从商品场景图中删除一个杂物。基础模型可能删错对象、漏删多个框中的某一个、连旁边的商品一起改掉，或者留下红框。成功不能只看“杂物不见了”，还要看保留内容与补全区域是否合理。

## 训练资料

| 版本 | 样本 | rank | 学习率 / 优化器 | 步数 |
|---|---:|---:|---|---:|
| Preview | 50 对，框标注与手工处理目标图 | 16 | 1e-4 / AdamW | 5,000 |
| Turbo | 80 对，同类配对方式 | 16 | 1e-4 / AdamW | 4,000 |

保存精度 BF16，触发指令均为 `Remove the red highlighted object from the scene`。Turbo 权重主文件为 `Qwen-Image-2.1-Object-Remover-Bbox-turbo-4000.safetensors`。模型卡未提供完整训练集下载，因此目前只能复用权重与任务设计，不能声称已复现训练数据。

## 为什么 Turbo 名称不能直接当作速度证据

作者说兼容快速 Turbo 与标准流程，但模型卡的多个消除对比仍标注 **40 步**，未给出统一、完整的 Turbo 调度参数与同条件速度表。因此这个名字不等于“单独加载即可四步完成”。应先按标准流程验证功能，再确定使用哪个 Turbo 基座/适配器及 scheduler。

## 当前证据

页面有输入、无 LoRA、有 LoRA 的比较图，涉及多个对象和阴影处理，但没有标准测试规模和总体通过率。部分文字描述没有充分区分是哪一列失败，本文不把它改写成确定的提升比例。

小样本能教会红框协议，却不保证覆盖玻璃、镜面、头发、重复栅栏和多人遮挡等困难背景。

## 可落地的产品流程

拟议流程：框选目标 → 可编辑选区预览 → 生成两个候选 → 差异叠层检查 → 接受或撤销。导出时保留编辑记录。单框默认，多框进入实验模式，不直接承诺任意数量。

设计 60 张测试图，均衡覆盖单对象、多对象、重复纹理、反光、阴影、部分遮挡。验收同时包含：目标移除率、红标记残留、未选对象保留、背景断裂、阴影/反射一致性。

评测 mask 应包含目标的阴影与反射影响区，否则模型合理移除投影也会被“背景变化”指标惩罚。阴影是否保留要按光源归属判断，不能设成“所有阴影都保留”的死规则。

## 后续训练的核心

如果失败集中在误删其他物体，应加入“相邻外观相似对象但只框其中一个”的训练对；若补全有断线，就补充地砖、墙缝、栏杆等连续结构。根据失败类型补样本，优先于继续堆通用好图。

来源：[Preview 模型卡](sources/model-cards/prithivMLmods__Qwen-Image-2.1-Object-Remover-Bbox-Preview.md)、[Turbo 模型卡](sources/model-cards/prithivMLmods__Qwen-Image-2.1-Object-Remover-Bbox-turbo.md)。
