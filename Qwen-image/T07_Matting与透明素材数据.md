# T07 RGB/RGBA 与透明边缘训练数据

## 研究目的

分析从 RGB 照片中提取透明主体需要哪些训练数据，重点考察毛发、薄纱等细边缘在更换背景后的表现。

## 问题定义

先确定输出需要什么。主体定位需要二值 mask，预测细边缘的透明度需要连续 alpha，可换底的 RGBA 素材还需要去除原背景影响后的前景颜色。

## 当前答案与取舍

PPR10K 的 [masks_full](技术资料索引来源/ppr10k/README.md) 是全分辨率二值标注，适合定位人物。当一根发丝只覆盖半个像素时，二值 mask 只能将该像素整体归入人物或背景，无法表达部分覆盖。连续 alpha 可以表达这部分差异。

### 公开数据的用途

| 数据 | 提供的内容 | 用途 |
|---|---|---|
| [AM-2k](https://github.com/JizhiziLi/GFM#am-2k) | 20 类动物，2,000 张高分辨率自然图像和人工 alpha 标注 | 毛发抠图，可按官方训练和测试划分选样 |
| [AIM-500](https://github.com/JizhiziLi/AIM#aim-500) | 500 张自然图像和人工 alpha 标注，其中人像 100 张、动物 200 张、透明物体 34 张 | 官方测试集，可分别检查人像、动物毛发和透明物体的效果 |
| [BG-20k](https://github.com/JizhiziLi/GFM#bg-20k) | 2 万张不含显著主体的高分辨率背景图 | 与干净前景和 alpha 合成，制作更换背景的配对 |
| [DIS5K](https://github.com/xuebinqin/DIS)、PPR10K | 前景或人物的二值 mask | 主体定位和区域选择 |

上述数量和标注类型来自项目说明。AM-2k 的主体是动物，AIM-500 中的人像用于测试。高分辨率人像训练仍需补充带有可靠发丝标注和前景颜色的样本。

### 已有 alpha 的素材为什么仍有白边

在线性颜色空间中，合成图像满足 $I = \alpha F + (1 - \alpha)B$。$F$ 表示前景颜色，$B$ 表示背景颜色，$I$ 是照片中观测到的颜色，$\alpha$ 是前景的像素覆盖率或不透明度。

以白墙前的黑色发丝为例。设黑色为 0、白色为 1，发丝覆盖一半像素，即 α = 0.5。原图中该像素的值是 0.5。如果直接把原图的 RGB 当作前景色，再按相同的 alpha 合成到黑底上，结果是 **0.5 × 0.5 = 0.25**。实际黑发叠在黑底上应为 0，这部分残留的亮度来自原来的白墙。

自然图像和对齐的 alpha 可以训练透明度预测。制作可换底的 RGBA 素材，还要取得或估计干净的前景颜色。采用直通 alpha 时，RGB 保存 $F$，合成时再乘以 $\alpha$。采用预乘 alpha 时，RGB 已保存 $\alpha F$，合成时直接使用该项。

### 跨背景检查

在原始尺寸下，黑底容易暴露白边，白底容易暴露暗边，与原背景色差较大的纯色底便于观察残留色。对于薄纱等半透明区域，还需检查新背景是否自然透出。玻璃等有明显折射的物体更复杂，单一 alpha 无法描述背景图案随折射发生的位移。

同一前景即使合成到二十张不同背景上，仍只对应一个独立前景。训练集和测试集按前景分组，才能检验模型对新主体的泛化能力。

## 相关数据与代码

[GFM 项目说明](技术资料索引来源/matting/GFM_README.md)提供 AM-2k 和 BG-20k 的入口。[AIM 项目说明](技术资料索引来源/matting/AIM_README.md)列出了测试集的类别分布。数据协议见 [AM-2k](https://jizhizili.github.io/files/gfm_datasets_agreements/AM-2k_Dataset_Release_Agreement.pdf)、[BG-20k](https://jizhizili.github.io/files/gfm_datasets_agreements/BG-20k_Dataset_Release_Agreement.pdf) 和 [AIM-500](https://jizhizili.github.io/files/aim_dataset_agreement/AIM-500_Dataset_Release_Agreement.pdf)。
