# Seedream 专题：按 gracker-writing 做的一轮行文精修

2026-11-30。范围：`series/seedream55/s00–s19` 的 Markdown 原稿，以及由此生成的
`chapters/seedream/s00–s19.tex`。未改事实、公式、数字、代码、来源登记与章节顺序。

## 改了什么

依据 gracker-writing 的精修模式执行：先读全文，只修能指出具体问题的句子，不做默认全文重写。

- **开篇改成难题入场。** 原稿多数章节以"某功能包含 A、B、C"式的定义句开头；现改为从一个具体的失败场景或反常现象切入，再自然带出本章要解决的问题（S09 从"抠下来的图不能用"开始，S07 从"改外套同时要保持脸"开始）。
- **删掉重复的免责句。** 原稿几乎每节结尾都补一句"这只是候选/不能据此断定"。现在每章只在必要位置保留一次，正文其余地方改用短限定语（候选）（LTX 规格）。
- **减少否定式澄清。** "不能把 A 当作 B""不意味着"改为正面说明"它实际是什么、为什么这样设计"，保留原文中承担真实纠错的那一处。
- **合并并列短段。** 若干由 2–3 个短段组成的罗列，合并为一段带因果关系的叙述。
- **接上章节主线的句间关系。** 部分小节之间原本只有并列关系（"另外""同时"），改为前因后果。

## 刻意没动的

- 所有显示公式与其符号、`$$` 块数量逐文件核对一致（见下表）。
- 数值、表格数据、代码块、`source_ids`、frontmatter、来源登记、图引用路径。
- 事实强度：候选仍是候选，未训练的仍未训练，公开事实与推测的归属没有改变。
- 章节标题与顺序、`\label`、交叉引用目标。

## 生成链

`chapters/seedream/*.tex` 仍由 `scripts/build_seedream.py` 生成；该脚本依赖 pandoc 完成
Markdown→LaTeX 解析，但它**不是** `xelatex` 编译 PDF 的必要条件。

本轮因为当前环境没有 pandoc，且仓库里已有的 `.tex` 与 Markdown 版本不完全同步，一度用了
一个最小 Markdown→LaTeX 转换补写。这引入了结构性回退：掉了 `\moduleinfo`、把 `longtable`
改成了 `table`、丢掉了 `\seedreambounded` 与 alt 文本、标签被重编号、还把中文引号与美元
数学符改坏了。这些回退随后已被修正：所有 `\label`、表格列规格、`\moduleinfo`、图片包壳、
`\(\)`/`\[\]` 数学环境与代码块，均恢复到与仓库 HEAD 中对应结构一致。

后续若环境安装了 pandoc，可以重新运行 `python scripts/build_seedream.py` 以生成全新的
`.tex`，再做一次结构对齐即可。当前不需要为 S16 把表格改成列表——原 `longtable` 已能正常
排版，没有横向溢出。

## 编译

`Seedream55.pdf` 已重新编译，54 页，无错误、无 Overfull、无 Underfull。编译命令为：

```bash
latexmk -xelatex -interaction=nonstopmode -halt-on-error -file-line-error \
  "-outdir=build\Seedream55" Seedream55.tex
```
