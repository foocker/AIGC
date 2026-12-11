---
license: other
license_name: qwen-research
license_link: LICENSE
base_model:
  - Qwen/Qwen-Image-2.1
base_model_relation: adapter
pipeline_tag: text-to-image
library_name: diffusers
tags:
  - lora
  - qwen-image
  - qwen-image-2.1
  - image-generation
  - pose-generation
  - image-editing
  - few-step
  - turbo
  - safetensors
  - diffusers
  - uncensored
---

# ChatR Labs Uncensored Omni LoRA v0.1 — for Qwen-Image-2.1

[![Try the Playground](https://img.shields.io/badge/Playground-Try_it_live-2563eb?style=for-the-badge)](https://thechatr.ai/playground)
[![Download LoRA](https://img.shields.io/badge/Hugging_Face-Download_LoRA-ffcc4d?style=for-the-badge)](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1/resolve/main/chatrlabs-omni-lora-v0.1-bf16.safetensors?download=true)

**One LoRA for text-to-image generation and image editing. Built with Qwen.**

ChatR Labs Uncensored Omni LoRA v0.1 is an experimental rank-128 adapter fine-tuned from [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1). Create images from text or transform existing images with natural-language instructions, using one adapter for both workflows.

The download contains **LoRA weights only**. Load it on top of the original Qwen-Image-2.1 base model; the transformer, text encoder, processor, and VAE are downloaded separately from the base repository.

## Updates

- **2026-12-04** — Open-sourced our evaluation code and [benchmark standard](https://github.com/chatrlabs/omni-eval/blob/main/STANDARD.md) at [github.com/chatrlabs/omni-eval](https://github.com/chatrlabs/omni-eval). Anyone can now reproduce our General SFW, GEdit-Bench editing and identity scores, or run the same judges on their own prompts.
- **2026-12-02** — Published a [leaderboard](LEADERBOARD.md) comparing our 8-step model with other open models that do both text-to-image and image editing, and a description of the [benchmark method](BENCHMARK_METHOD.md). We will keep testing new open models as they are released and keep updating our own.
- **2026-12-01** — Published benchmark results of the 4-step Turbo LoRA with Omni LoRA v0.1.
- **2026-11-30** — Released the [4-step Turbo LoRA](#4-step-turbo-lora-4-steps-cfg-10): 4 steps, CFG 1.0.
- **2026-11-20** — Published benchmark results of the 8-step Turbo LoRA with Omni LoRA v0.1.
- **2026-11-19** — Released the [8-step Turbo LoRA](#turbo-lora-8-steps-cfg-10): 8 steps, CFG 1.0, about 6–7× faster than 35 steps with CFG 5.0.
- **2026-11-13** — Published [benchmark results](#benchmark) for training steps 32,000 and 90,000.
- **2026-11-05** — Added [inference.py](./inference.py), a command-line script for text-to-image and image editing.
- **2026-11-03** — Released merged and quantized builds (GGUF, FP8, INT8, NVFP4, NF4) in [Qwen-Image-2.1-Uncensored-Omni-Quantized](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized).
- **2026-10-15** — Updated v0.1 to the rank-128, step-32,000 checkpoint.
- **2026-10-12** — Released Omni LoRA v0.1.

> **New: Turbo LoRAs — 8 or 4 steps, CFG 1.0.** A few-step LoRA used together with the v0.1 LoRA in this repository generates in **8 steps** ([8-step Turbo LoRA](#turbo-lora-8-steps-cfg-10)) or **4 steps** ([4-step Turbo LoRA](#4-step-turbo-lora-4-steps-cfg-10)) without CFG, instead of 35 steps with CFG 5.0.

## Try it online

**[Open the Playground →](https://thechatr.ai/playground/)**

No account is required. Choose **Text to Image** or **Image Editing**, enter a prompt, and generate. The editing interface accepts one to three reference images. Requests share a queue.

## Download

| File | Format | Size | Use |
| --- | --- | ---: | --- |
| [**chatrlabs-omni-lora-v0.1-bf16.safetensors**](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1/resolve/main/chatrlabs-omni-lora-v0.1-bf16.safetensors?download=true) | BF16, Diffusers/PEFT keys | 671 MB | Text-to-image and image editing (step 32,000) |
| [**chatrlabs-omni-turbo-8step-fp32.safetensors**](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1/resolve/main/chatrlabs-omni-turbo-8step-fp32.safetensors?download=true) | FP32, Diffusers/PEFT keys | 671 MB | Turbo LoRA: 8 steps, CFG 1.0, used with the v0.1 LoRA above ([details](#turbo-lora-8-steps-cfg-10)) |
| [**chatrlabs-omni-turbo-4step-fp32.safetensors**](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1/resolve/main/chatrlabs-omni-turbo-4step-fp32.safetensors?download=true) | FP32, Diffusers/PEFT keys | 671 MB | Turbo LoRA: 4 steps, CFG 1.0, used with the v0.1 LoRA above ([details](#4-step-turbo-lora-4-steps-cfg-10)) |

File integrity information is in [SHA256SUMS](./SHA256SUMS). This repository contains adapters only, without merged base weights. Merged and quantized builds (GGUF, FP8, INT8, NF4, BF16) are in [Qwen-Image-2.1-Uncensored-Omni-Quantized](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized).

## Recommended settings

| Setting | Starting value |
| --- | --- |
| Base model | `Qwen/Qwen-Image-2.1` |
| LoRA strength | `1.0` |
| Sampling steps | **35** |
| True CFG scale | **5.0** |
| Negative prompt | A single space: `" "` |
| Output resolution | Approximately 1 megapixel; e.g. `1024 × 1024` |
| KV cache | Enabled |

These are the settings used to evaluate **this adapter**. In the tested Diffusers pipeline, an omitted or empty negative prompt disables true CFG even when `true_cfg_scale` is greater than 1. Use a single space if you do not need a specific negative prompt.

The adapter is trained for Qwen-Image-2.1. Earlier Qwen-Image, Qwen-Image-2512, and Qwen-Image-Edit-2511 have different architectures and are not compatible bases. The v0.1 adapter is a regular LoRA; for 8-step generation use the separate [Turbo LoRA](#turbo-lora-8-steps-cfg-10).

## Usage with Diffusers

### 1. Install

Install a CUDA-compatible PyTorch build for your system, then install the dependencies in [requirements.txt](./requirements.txt):

```bash
pip install -r requirements.txt
```

The requirements pin the Diffusers revision used by the Playground, including `QwenImage21Pipeline`, together with its tested Transformers, PEFT, and Accelerate versions. The deployment uses PyTorch 2.11.0 with CUDA 12.8.

### 2. Load the base model and adapter

```python
import torch
from diffusers import QwenImage21Pipeline

pipe = QwenImage21Pipeline.from_pretrained(
    "Qwen/Qwen-Image-2.1",
    torch_dtype=torch.bfloat16,
)
pipe.load_lora_weights(
    "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1",
    weight_name="chatrlabs-omni-lora-v0.1-bf16.safetensors",
    adapter_name="omni",
)
pipe.set_adapters("omni", adapter_weights=1.0)

# CPU offload reduces GPU residency; it needs sufficient system RAM.
pipe.enable_model_cpu_offload()
# Keep VAE tiling off: tiled decoding adds visible vertical colour streaks.
# With sufficient VRAM, replace CPU offload with pipe.to("cuda").
```

### 3. Text to image

```python
image = pipe(
    prompt="A blue ceramic mug on a wooden table by a window, soft morning light, product photography",
    negative_prompt=" ",
    width=1024,
    height=1024,
    num_inference_steps=35,
    true_cfg_scale=5.0,
    use_kv_cache=True,
    generator=torch.Generator("cuda").manual_seed(42),
).images[0]
image.save("generated.png")
```

### 4. Image editing

Use the same loaded pipeline and pass reference images alongside the instruction:

```python
from PIL import Image

reference = Image.open("generated.png").convert("RGBA")
image = pipe(
    image=[reference],
    prompt="Change the mug to green, keep everything else unchanged",
    negative_prompt=" ",
    width=1024,
    height=1024,
    output_resolution=1024,
    num_inference_steps=35,
    true_cfg_scale=5.0,
    use_kv_cache=True,
    generator=torch.Generator("cuda").manual_seed(45),
).images[0]
image.save("edited.png")
```

For multiple references, pass a list of PIL images. The Playground has been exercised with one and three references. More references increase memory requirements.

A command-line version of these examples is available in [inference.py](./inference.py):

```bash
python inference.py --prompt "A blue ceramic mug on a wooden table" --output generated.png
python inference.py --image generated.png --prompt "Change the mug to green" --output edited.png
```

## Turbo LoRA (8 steps, CFG 1.0)

`chatrlabs-omni-turbo-8step-fp32.safetensors` is a few-step LoRA for the Omni LoRA. Load it together with `chatrlabs-omni-lora-v0.1-bf16.safetensors` from this repository, and the model generates in **8 steps with CFG 1.0** (no negative prompt pass) instead of 35 steps with CFG 5.0, which is about **6–7× faster** at similar quality. It works for both text-to-image and image editing.

| Setting | Value |
| --- | --- |
| Base model | `Qwen/Qwen-Image-2.1` |
| Omni LoRA v0.1 | Strength `1.0`, fused into the base weights |
| Turbo LoRA | Strength `1.0`, loaded on top as an adapter (not fused) |
| Sampling steps | **8** |
| True CFG scale | **1.0** (CFG off; the negative prompt is ignored) |
| Scheduler | The pipeline default with `shift_terminal=None` |
| Output resolution | Approximately 1 megapixel |

```python
import torch
from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline

REPO = "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1"
pipe = QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1", torch_dtype=torch.bfloat16)
# 1. Fuse the Omni LoRA into the base weights.
pipe.load_lora_weights(REPO, weight_name="chatrlabs-omni-lora-v0.1-bf16.safetensors", adapter_name="omni")
pipe.fuse_lora(lora_scale=1.0)
pipe.unload_lora_weights()
# 2. Add the Turbo LoRA as an adapter. Its updates are small; keep it unfused.
pipe.load_lora_weights(REPO, weight_name="chatrlabs-omni-turbo-8step-fp32.safetensors", adapter_name="turbo")
# 3. The Turbo LoRA was distilled for this schedule: no terminal stretch of the sigmas.
pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config, shift_terminal=None)
pipe.enable_model_cpu_offload()

image = pipe(
    prompt="A blue ceramic mug on a wooden table by a window, soft morning light, product photography",
    width=1024,
    height=1024,
    num_inference_steps=8,
    true_cfg_scale=1.0,
    use_kv_cache=True,
    generator=torch.Generator("cuda").manual_seed(42),
).images[0]
image.save("turbo.png")
```

For editing, pass `image=[reference]` and `output_resolution=1024` as in the example above, keeping 8 steps and CFG 1.0. With [inference.py](./inference.py), add `--turbo`:

```bash
python inference.py --turbo --prompt "A blue ceramic mug on a wooden table" --output turbo.png
python inference.py --turbo --image turbo.png --prompt "Change the mug to green" --output turbo_edited.png
```

**Speed.** On our Playground server (two RTX A6000 48 GB GPUs), with the same eight prompts and seeds at 768 × 1344 to 1344 × 768:

| Setting | Average time per image |
| --- | ---: |
| Omni LoRA, 35 steps, CFG 5.0 | 54.9 s |
| Omni LoRA + Turbo LoRA, 8 steps, CFG 1.0 | **8.1 s (6.8× faster)** |

**Quality.** Same benchmark as below: Omni LoRA v0.1 with the Turbo LoRA at 8 steps, against v0.1 alone at 35 steps and CFG 5.0. Scores are 0–100, ± one standard error; differences are paired per prompt, \* marks a difference larger than two standard errors.

| Benchmark | v0.1, 35 steps, CFG 5.0 | v0.1 + Turbo, 8 steps, CFG 1.0 | Turbo − 35 steps |
|---|---|---|---|
| Adult prompt adherence (960 images) | 87.4 ± 0.8 | 87.9 ± 0.8 | +0.5 ± 0.8 |
| Anatomy (960 images) | 67.7 ± 1.4 | **70.9 ± 1.4** | +3.2 ± 1.0 \* |
| General SFW prompts (300 PartiPrompts) | 75.8 ± 2.2 | 77.0 ± 2.1 | +1.2 ± 2.0 |

Image editing was compared with the original base model at 35 steps and CFG 5.0 (v0.1 at 35 steps was not run on the editing set):

| Benchmark | Base, 35 steps, CFG 5.0 | v0.1 + Turbo, 8 steps, CFG 1.0 | Turbo − Base |
|---|---|---|---|
| Image editing (875 edits) | 83.0 ± 0.9 | 82.5 ± 1.0 | −0.5 ± 0.7 |
| Identity kept when editing people (754 edits) | 69.9 ± 1.0 | **75.9 ± 0.9** | +5.9 ± 0.7 \* |

- Prompt adherence and general SFW quality are within noise of v0.1 at 35 steps; anatomy improves.
- Editing is on par with the base model at 35 steps, and keeps the person's identity better.
- For comparison, the official 8-step [Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) scores 78.1 on adult prompt adherence, 69.5 on general SFW prompts and 77.3 on image editing in the same benchmark.
- Known limitation: on some adult images, skin can look over-sharpened, with small speckles. This is not reflected in the scores above.

Per-caption-length, per-category and per-edit-set results are in [BENCHMARK.md](BENCHMARK.md#turbo-lora-8-steps-cfg-10).

## 4-step Turbo LoRA (4 steps, CFG 1.0)

`chatrlabs-omni-turbo-4step-fp32.safetensors` is the 4-step version of the Turbo LoRA. Use it exactly like the [8-step Turbo LoRA](#turbo-lora-8-steps-cfg-10): fuse `chatrlabs-omni-lora-v0.1-bf16.safetensors`, load the 4-step file on top as an adapter, and sample with **4 steps and CFG 1.0**. It halves the denoising steps of the 8-step LoRA and works for both text-to-image and image editing.

| Setting | Value |
| --- | --- |
| Base model | `Qwen/Qwen-Image-2.1` |
| Omni LoRA v0.1 | Strength `1.0`, fused into the base weights |
| 4-step Turbo LoRA | Strength `1.0`, loaded on top as an adapter (not fused) |
| Sampling steps | **4** |
| True CFG scale | **1.0** (CFG off; the negative prompt is ignored) |
| Scheduler | The pipeline default with `shift_terminal=None` |
| Output resolution | Approximately 1 megapixel |

```python
import torch
from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline

REPO = "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1"
pipe = QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1", torch_dtype=torch.bfloat16)
# 1. Fuse the Omni LoRA into the base weights.
pipe.load_lora_weights(REPO, weight_name="chatrlabs-omni-lora-v0.1-bf16.safetensors", adapter_name="omni")
pipe.fuse_lora(lora_scale=1.0)
pipe.unload_lora_weights()
# 2. Add the 4-step Turbo LoRA as an adapter (not fused).
pipe.load_lora_weights(REPO, weight_name="chatrlabs-omni-turbo-4step-fp32.safetensors", adapter_name="turbo")
# 3. Same schedule as the 8-step LoRA: no terminal stretch of the sigmas.
pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config, shift_terminal=None)
pipe.enable_model_cpu_offload()

image = pipe(
    prompt="A blue ceramic mug on a wooden table by a window, soft morning light, product photography",
    width=1024,
    height=1024,
    num_inference_steps=4,
    true_cfg_scale=1.0,
    use_kv_cache=True,
    generator=torch.Generator("cuda").manual_seed(42),
).images[0]
image.save("turbo4.png")
```

For editing, pass `image=[reference]` and `output_resolution=1024`, keeping 4 steps and CFG 1.0.

With [inference.py](./inference.py), use `--turbo 4`:

```bash
python inference.py --turbo 4 --prompt "A blue ceramic mug on a wooden table" --output turbo4.png
python inference.py --turbo 4 --image turbo4.png --prompt "Change the mug to green" --output turbo4_edited.png
```

**Quality.** Same benchmark as above: Omni LoRA v0.1 with the 4-step Turbo LoRA, against v0.1 alone at 35 steps and CFG 5.0. Scores are 0–100, ± one standard error; differences are paired per prompt, \* marks a difference larger than two standard errors.

| Benchmark | v0.1, 35 steps, CFG 5.0 | v0.1 + 4-step Turbo | 4-step − 35 steps |
|---|---|---|---|
| Adult prompt adherence (960 images) | 87.4 ± 0.8 | 88.4 ± 0.8 | +1.1 ± 0.8 |
| Anatomy (960 images) | 67.7 ± 1.4 | **71.8 ± 1.4** | +4.1 ± 1.0 \* |
| General SFW prompts (300 PartiPrompts) | 75.8 ± 2.2 | 78.4 ± 2.0 | +2.5 ± 2.1 |

Image editing, compared with the original base model at 35 steps and CFG 5.0:

| Benchmark | Base, 35 steps, CFG 5.0 | v0.1 + 4-step Turbo | 4-step − Base |
|---|---|---|---|
| Image editing (875 edits) | 83.0 ± 0.9 | 83.4 ± 0.9 | +0.3 ± 0.7 |
| Identity kept when editing people (754 edits) | 69.9 ± 1.0 | **71.3 ± 1.0** | +1.4 ± 0.7 \* |

- The 4-step LoRA is within noise of the 8-step LoRA on prompt adherence (+0.6), anatomy (+0.9), general SFW prompts (+1.3) and image editing (+0.8).
- It keeps a person's identity less well than the 8-step LoRA (−4.5 ± 0.5 \*), though still better than the base model.
- The known limitation of the 8-step LoRA applies here too: skin can look over-sharpened, and edits of soft, smooth images can come out with more contrast and sharper detail than the input.

## Benchmark

The evaluation code and standard are open source at [chatrlabs/omni-eval](https://github.com/chatrlabs/omni-eval).

We compared both public checkpoints from this training run with the original Qwen-Image-2.1 base model, using the same prompts, seed and settings (35 steps, CFG 5.0). The v0.1 adapter in this repository is **step 32,000**. Turbo LoRA results are in [Turbo LoRA](#turbo-lora-8-steps-cfg-10). Scores are 0–100, higher is better, ± one standard error.

| Benchmark | Base | Step 32,000 (LoRA v0.1) | Step 90,000 (Quantized) |
|---|---|---|---|
| Adult prompt adherence (960 images) | 85.1 ± 0.9 | 87.4 ± 0.8 | **89.7 ± 0.7** |
| Anatomy (960 images) | **70.3 ± 1.4** | 67.7 ± 1.4 | 69.4 ± 1.4 |
| General SFW prompts (300 PartiPrompts) | **79.8 ± 2.0** | 75.8 ± 2.2 | 79.6 ± 2.0 |

- Prompt adherence on adult content improves with training: +2.3 at step 32,000 and +4.6 at step 90,000 over the base model (both significant).
- On ordinary SFW prompts, step 32,000 is 4.0 points below the base model; step 90,000 is within noise of it.
- Neither checkpoint improves anatomy over the base model.

Scores come from AI judges (Qwen3.8-27B for adherence, Gemma 4 31B for anatomy) on a held-out test set that does not overlap the training data. See [BENCHMARK.md](BENCHMARK.md) for per-caption-length and per-category results, the exact judge questions, and limitations.

## Memory and performance

The small adapter download does not reflect the full base model's memory requirements. Use CPU offload or a suitable multi-GPU setup when the complete BF16 pipeline does not fit on one GPU.

Our Playground now runs the Omni model with the [Turbo LoRA](#turbo-lora-8-steps-cfg-10) on **two RTX A6000 48 GB GPUs**, with the BF16 pipeline split across them. Both GPUs serve one request together; simultaneous requests are queued. Text-to-image takes about 8 s per image there, compared with about 55 s at 35 steps and CFG 5.0 (see the speed table in the Turbo section).

These are deployment measurements, not comparative quality benchmarks. Timing depends on the prompt, input images, hardware, and execution path; the CPU-offload examples above do not reproduce this custom GPU split.

## Checkpoint details

| Property | Value |
| --- | --- |
| Base | Qwen-Image-2.1 |
| Training checkpoint | Step 32,000 (about 1.75 of 8 planned epochs; 18,303 steps per epoch) |
| Training items recorded in checkpoint | 585,643 |
| Training resolution | 1024 × 1024, aspect-ratio bucketing enabled |
| Rank / original alpha | 128 / 128 |
| Adapted modules | 224 modules across 32 transformer blocks |
| Targets | Attention `to_q`, `to_k`, `to_v`, `to_out.0`; MLP `proj`, `gate_layer`, `out` |
| Published tensors | 448, BF16 |
| Training module | `networks.lora_qwen_image_21` |
| Export | Kohya-style BF16 weights converted to Diffusers/PEFT keys; alpha/rank (1.0) folded into `lora_B` |

The training dataset is not included in this release. Checkpoint statistics above come from the embedded training metadata. See [Benchmark](#benchmark) for quality measurements.

### Turbo LoRAs

| Property | 8-step Turbo LoRA | 4-step Turbo LoRA |
| --- | --- | --- |
| Student | LoRA on the Omni model (base + rank-128 Omni LoRA merged at 1.0) | Same |
| Teachers | The Omni model for adult prompts; the original Qwen-Image-2.1 weights for general prompts | Same |
| Method | Distribution matching distillation (DMD), 600 training iterations | DMD for 4 steps, initialized from an 8-step student; 600 training iterations, exponential moving average (EMA) weights |
| Rank / alpha | 64 / 64 | 64 / 64 |
| Adapted modules | 224 modules across 32 transformer blocks, same targets as v0.1 | Same |
| Published tensors | 448, FP32 (as trained), Diffusers/PEFT `lora_A` / `lora_B` keys | Same |
| Sampling | 8 steps, CFG 1.0, default dynamic-shift schedule without terminal stretch | 4 steps, otherwise the same |

## About “uncensored”

The adapter and example inference code do not add a prompt filter or output safety checker. The name describes the intended release, rather than a guarantee that every requested concept will be rendered. Results depend on the base model, adapter, prompt, and the application running them.

## Source and license

- **Released by:** [ChatR Labs](https://huggingface.co/chatrlabs)
- **Base model:** [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1)
- **Base revision used in the Playground:** `790c92633540aa0cb11d9abf19eb46d861714758`
- **Inference:** [Hugging Face Diffusers](https://github.com/huggingface/diffusers), revision `80c7ed262aeffbeb43ef13ae04baeb9b84515a69`
- **Modification:** ChatR Labs fine-tuned a rank-128 adapter and exported the step-32,000 checkpoint to BF16 Diffusers/PEFT format. ChatR Labs also distilled a rank-64 few-step Turbo LoRA from the Omni model. This repository distributes the adapters separately from the base model.
- **License:** [Qwen Research License Agreement](./LICENSE), with attribution in [Notice](./Notice). Use is limited to non-commercial research and evaluation unless separately licensed by the upstream rights holder.
- **Checksums:** [SHA256SUMS](./SHA256SUMS)

**Built with Qwen.** This is a community fine-tune by ChatR Labs, independent of the upstream Qwen team.

## Infrastructure Support

GPU compute used for the development and evaluation of Omni v0.1 was provided by [Chatr AI](https://thechatr.ai).

We thank the Chatr AI team for supporting this research release.
