---
language:
- en
license: mit
size_categories:
- 1M<n<10M
pretty_name: OmniEdit
dataset_info:
  features:
  - name: omni_edit_id
    dtype: string
  - name: task
    dtype: string
  - name: src_img
    dtype: image
  - name: edited_img
    dtype: image
  - name: edited_prompt_list
    sequence: string
  - name: width
    dtype: int64
  - name: height
    dtype: int64
  - name: sc_score_1
    dtype: int64
  - name: sc_score_2
    dtype: int64
  - name: sc_reasoning
    dtype: string
  - name: pq_score
    dtype: int64
  - name: pq_reasoning
    dtype: string
  - name: o_score
    dtype: float64
  splits:
  - name: dev
    num_bytes: 1547839078.0
    num_examples: 700
  - name: train
    num_bytes: 2852916299223.88
    num_examples: 1202797
  download_size: 2978259415518
  dataset_size: 2854464138301.88
configs:
- config_name: default
  data_files:
  - split: dev
    path: data/dev-*
  - split: train
    path: data/train-*
tags:
- image
---


## OmniEdit

In this paper, we present OMNI-EDIT, which is an omnipotent editor to handle seven different image editing tasks with any aspect ratio seamlessly. Our contribution is in four folds: (1) OMNI-EDIT is trained by utilizing the supervision
from seven different specialist models to ensure task coverage. (2) we utilize importance sampling based on the scores provided by large multimodal models (like GPT-4o) instead of CLIP-score to improve the data quality. 

[📃Paper](https://tiger-ai-lab.github.io/OmniEdit/) | [🌐Website](https://tiger-ai-lab.github.io/OmniEdit/) | [💻Github](https://github.com/TIGER-AI-Lab/OmniEdit) | [📚Dataset](https://huggingface.co/datasets/TIGER-Lab/OmniEdit-Filtered-1.2M)


## Dataset Columns
The dataset contains the following columns:
- src, edited_img: they are the source and edited images.
- edited_prompt_list: they are the short and long editing instructions.
- task: this indicates the editing task, which has seven categories like addition, removal, background, environment, style, etc.
- sc_score_1 and sc_score_1: semantic consistency score assigned by our quality rater.
- pq_score: the perceptual quality score assigned by our quality rater.
- o_score: the overall score, which is the weighted average of sc and pq score.
- *_reasoning: the rationale for assigning these scores.

## Data Pipeline

We synthesize the large scale dataset through specialist distillation. Our synthesis pipeline is depicted in
<p align="center">
<img src="synthesis.png" width="800">
</p>

Our released version contains 1.2M pairs covering seven different skills like addition, swaping, removal, attribute modification, background change, environment change and sytle transfer. The dataset has been filtered with VIEScore.

## Comparison with Others

Our dataset has the most diverse, highest-quality image editing pairs of any resolution.
<p align="center">
<img src="comparison.png" width="800">
</p>


## Citation

If you find our paper useful, please cite us with
```
@article{wei2024omniedit,
  title={OmniEdit: Building Image Editing Generalist Models Through Specialist Supervision},
  author={Wei, Cong and Xiong, Zheyang and Ren, Weiming and Du, Xinrun and Zhang, Ge and Chen, Wenhu},
  journal={arXiv preprint arXiv:2411.07199},
  year={2024}
}
```
