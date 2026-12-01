# 关键数组机制与实际插图

书稿用六组公开实际插图讲解数据，不自绘训练样本，不下载完整数据集。

图片在`assets/seedream/examples/`，来源、页码、图号及裁切范围见`research/seedream55/real-examples.json`。SEED-Data-Edit、ImgEdit和Pico-Banana为论文展示的实际数据样例，Qwen图13为文字训练数据生产示例，图17为重建对照，Layered图3为模型分层结果；各自用途在正文说明。

`mechanisms.py`保留分块、流匹配、加权损失、单头联合注意力与保护合成的NumPy示例。这些代码只解释数组计算，不加载模型权重，也不替代真实VAE或主干。

在`tools/AIGC`运行：

~~~powershell
python examples/seedream55/verify_arrays.py
~~~

检查包括分块往返、插值方向、无效位不影响损失或注意力，以及保护区直接复制。没有创建图片数据，没有执行完整模型训练或生成。

`scripts/extract_seedream_examples.py`从工作区已保存的公开论文中裁取少量图示，同时保存供Markdown阅读的PNG和供TeX嵌入的PDF；它不访问或下载数据集压缩包。
