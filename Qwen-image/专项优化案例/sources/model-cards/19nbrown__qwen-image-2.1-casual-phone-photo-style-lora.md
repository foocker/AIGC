---
base_model: Qwen/Qwen-Image-2.1
pipeline_tag: text-to-image
tags:
  - lora
  - qwen-image-2.1
  - image-generation
---

# Casual Phone Photo Style LoRA

A style adapter trained for Qwen Image 2.1 text-to-image generation.

- Trigger word: `lbxstyle`
- Suggested starting LoRA scale: `0.8` (adjust to taste)
- Training: 126 image-caption pairs, rank 32, 3 epochs, with 5 repeats per image.

Include `lbxstyle` in the prompt to activate the learned style. Keep the prompt's
subject and setting explicit; the adapter is intended to contribute the shared
casual phone-photo aesthetic rather than replace the requested content.

## SpicyAPI

Use the Qwen Image 2.1 LoRA text-to-image model with a direct URL to the
Safetensors file:

```json
{
  "model": "alibaba/qwen-image-2.1-lora/text-to-image",
  "input": {
    "prompt": "lbxstyle, [your scene description]",
    "loras": [
      {
        "path": "https://huggingface.co/19nbrown/qwen-image-2.1-casual-phone-photo-style-lora/resolve/main/lbxstyle-qwen-image-2.1-step-1890.safetensors",
        "scale": 0.8
      }
    ]
  }
}
```

This is a small, single-run style fine-tune; compare generations at a few LoRA
scales before relying on it for a large batch.
