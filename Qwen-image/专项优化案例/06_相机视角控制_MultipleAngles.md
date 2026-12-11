# 06｜相机视角控制：Multiple-Angles 与 QMA

对象：[akhaliq/Multiple-Angles](https://huggingface.co/akhaliq/Qwen-Image-2.1-Multiple-Angles-LoRA)、[gribbliest/QMA](https://huggingface.co/gribbliest/qwen-image-2.1-qma-camera-angles)。两者都在 Qwen-Image-2.1 上训练，输入参考图和相机指令，生成另一个视角。

## 痛点：改写文字不一定真的移动相机

商品图、角色设定和分镜会需要背面、侧面、俯视图。基础模型可能继续复制原图构图，即使提示词写着“背面”。另一方面，模型也可能确实换了视角，却改变了商品结构或角色身份。

因此至少要同时检查**目标视角、主体身份、可见结构、背景合理性**。视角图像是生成的推断，不是物理扫描；参考图没展示的背部结构不能当成真实商品资料。

## 方案 A：Multiple-Angles

提示语法为 `<mva> {azimuth}, {elevation}[ close-up]`。模型卡列出 12 个方位角标签、4 个仰俯角标签，以及近景变体。**页面另写“36 poses/72 framings”，与 12×4 的枚举不一致；实际可用组合应按标签和验证结果确认，不沿用其总数。**

v1 为 5,028 对样本、rank 32、512²、2,500 步，基座使用 int8；v2 为 **13,328 对样本、rank 64、BF16 基座、2,500 步**。数据来自 Dome-Objaverse 和筛选许可后的绑定角色渲染。注意“BF16 full precision”描述的是基座精度，v2 仍是 LoRA，不是全参数训练。

v2 推荐 step 1,500，文件在 `checkpoints_v2/`。v1 推荐 step 1,000。作者发布了[训练集 v2](https://huggingface.co/datasets/akhaliq/qwen21-multiple-angles-train-v2)、训练曲线和分阶段图像，适合研究中途检查点为何可能优于末步。

## 方案 B：QMA

语法为 `<qma> {azimuth} {elevation} {distance}`，8 方位、4 高度、3 距离，96 种组合。作者使用照片与 Blender 渲染配对，**rank 64、3,000 步、512/1024 分辨率**。推荐强度 1.0、30 步、CFG 3、Euler、simple，约 1MP 输出。

QMA 的方向相对原始相机，而不是主体解剖学意义上的左右。其 `<qma>` 不能替换成另一项目的 `<mva>`。模型卡没有给出完整训练集下载与统一量化对照。

## 评测为何容易误判

Multiple-Angles v1 的 144 个测试案例中，CLIP 图像相似度均值为 LoRA **0.832**、基座 **0.857**。作者解释，CLIP 对同一物体的不同视角不敏感；原地不动也可能高分。不能把这个表写成 LoRA 定量优于基座，也不能仅凭该表断言视角能力无效。

正确方向是角度分类/姿态检索，加人工核对：同物体多张真实目标角度中，生成结果最接近哪张？另测身份与细节。v2 的现实照片证据规模仍小，不能替代系统评测。

## 产品化设计

拟议“相机旋钮”界面将角度、高度、距离分开；每次从原始参考图生成，保留不可见部位为模型推测的提示。用 20 个商品/角色，各测前、侧、后、俯视四类；同物体所有视角只能落入同一数据分区。

若电商要求展示真实背面，应索取背面原照；该功能适合概念图和分镜预览。角色和背景一起大角度旋转时，单独记录身份漂移与空间错误。

来源：[Multiple-Angles 快照](sources/model-cards/akhaliq__Qwen-Image-2.1-Multiple-Angles-LoRA.md)、[QMA 快照](sources/model-cards/gribbliest__qwen-image-2.1-qma-camera-angles.md)。
