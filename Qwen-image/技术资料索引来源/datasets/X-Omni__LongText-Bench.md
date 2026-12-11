---
license: apache-2.0
task_categories:
- text-to-image
language:
- en
- zh
size_categories:
- n<1K
---

# 📊Dataset Card for LongText-Bench

LongText-Bench, proposed in [X-Omni](https://arxiv.org/pdf/2507.22058), focuses on evaluating the performance on rendering longer texts in both English and Chinese.


## Leaderboard
| Method           | Open-source | Avg.    | English | Chinese |
|:-----------------|:-----------:|:-------:|:-------:|:-------:|
| Seedream 3.0     |             | 0.887   | 0.896   | 0.878   |
| X-Omni           | ✓           | 0.857   | 0.900   | 0.814   |
| GPT-4o           |             | 0.788   | 0.956   | 0.619   |
| BAGEL            | ✓           | 0.342   | 0.373   | 0.310   |
| OmniGen2         | ✓           | 0.310   | 0.561   | 0.059   |
| FLUX.1-dev       | ✓           | 0.306   | 0.607   | 0.005   |
| Kolors 2.0       |             | 0.294   | 0.258   | 0.329   |
| HiDream-I1-Full  | ✓           | 0.284   | 0.543   | 0.024   |
| BLIP3-o          | ✓           | 0.020   | 0.021   | 0.018   |
| Janus-Pro        | ✓           | 0.013   | 0.019   | 0.006   |
| Show-o2          | ✓           | 0.004   | 0.006   | 0.002   |


## Prompts Construction

Prompts in the LongText-Bench are meticulously curated through an automatic pipeline with manual post-review. In the first step, we define 8 common scenarios featuring text-rich contexts, including signboards, objects with labels, printed materials, web pages, slides, posters, captions, and dialogues. Subsequently, for each category, we instruct GPT-4o to generate 20 prompts for image generation comprising 10 prompts with short text content and 10 prompts with longer text content. After collecting the generated captions, we conduct manual review for each prompt and adjust the length of text content to achieve a more balanced distribution. With this prompt construction pipeline, we finally curate a total of 160 prompts covering 8 categories for evaluating long text rendering tasks.


## Prompts Statistics

For the English portion, the lengths of text content from the “short” category of LongText-Bench are concentrated within the range of 10-30 words, while those in the “long” category predominantly fall within the range of 30-50 words. In the Chinese subset, the majority of prompts in the “short” category contain 20 to 40 characters, whereas the text rendered in prompts from the “long” category typically exceeds 60 characters in length.

Comparison between LongText-Bench and OneIG-Bench text rendering task:

![image/png](https://cdn-uploads.huggingface.co/production/uploads/64e473f0b78bc92221ab1883/WEerRFovW6sB0GLBdDqLl.png)

## Uses

Refer to https://github.com/X-Omni-Team/X-Omni:

#### 1. Install environment for Qwen2.5-VL
```bash
pip install transformers==4.52.0
pip install qwen_vl_utils
```
#### 2. Sample results
Generate images according to prompts in 'text_prompts.jsonl' and 'text_prompts_zh.jsonl' and save according to the following structure:
```
├── <SAMPLE_DIR>/
│   ├── 0000_1.png
│   ├── 0000_2.png
│   ├── 0000_3.png
│   ├── 0000_4.png
│   ├── ...
│   ├── 0199_1.png
│   ├── 0199_2.png
│   ├── 0199_3.png
│   └── 0199_4.png
```
Make sure your generation results saved in the format: {prompt_id}_{repeat_id}.png, where prompt_id is provided in the prompt file and we uniformly sample each prompt four times to calculate the final results.
#### 3. Evaluation
Here we provide a distributed evaluation script with torch DDP:
```bash
cd textbench
bash eval.sh
```
Replace MODE and SAMPLE_FOLDER in this script according to your generation results in step2. Feel free to modify the related parameters according to your requirements. 

## Citation

If you find this project helpful for your research or use it in your own work, please cite our paper:
```bibtex
@article{geng2025xomni,
      author       = {Zigang Geng, Yibing Wang, Yeyao Ma, Chen Li, Yongming Rao, Shuyang Gu, Zhao Zhong, Qinglin Lu, Han Hu, Xiaosong Zhang, Linus, Di Wang and Jie Jiang},
      title        = {X-Omni: Reinforcement Learning Makes Discrete Autoregressive Image Generative Models Great Again},
      journal      = {CoRR},
      volume       = {abs/2507.22058},
      year         = {2025},
}
```