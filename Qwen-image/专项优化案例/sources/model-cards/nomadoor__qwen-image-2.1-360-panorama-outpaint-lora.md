---
license: other
license_name: qwen-research
license_link: https://huggingface.co/Qwen/Qwen-Image-2.1
base_model: Qwen/Qwen-Image-2.1
library_name: diffusers
tags:
  - lora
  - qwen-image
  - image-editing
  - panorama
  - "360"
  - equirectangular
---

# Qwen-Image-2.1 360° Panorama Outpaint LoRA — v0.1

An image-editing LoRA for **Qwen-Image-2.1**. It builds a whole 360° panorama from photos placed on a
2:1 equirectangular (ERP) canvas.

Place your photos on a 2:1 canvas and paint everything else pure green (`#00FF00`). The model fills the
green, lightly adjusts the placed photos so they join the panorama naturally, and returns one panorama
whose left and right edges meet.

File: `qwen_image_2_1_360_panorama_outpaint_lora_v0_1.safetensors`

## How to use

1. **Input image**: in ComfyUI, use the `Panorama Studio` node of
   [ComfyUI-Panorama-Stickers](https://github.com/nomadoor/ComfyUI-Panorama-Stickers) with a `#00FF00`
   background and place your images on it. Its output (a 2:1 ERP with the images placed, green elsewhere)
   is the input image.
2. **Prompt**: start with the trigger sentence. If you want, continue with what fills the green.

   ```
   Fill the green areas to complete a seamless 360° equirectangular panorama.
   ```

   A detailed description after it (what surrounds the photo, where, the direction of the light) lets you
   choose the content.

   ```
   Fill the green areas to complete a seamless 360° equirectangular panorama. Fill the green area with
   the rest of the Piazzetta San Marco in Venice at sunrise. Continue the stone pavement from the placed
   photo across the whole ground ... Keep the placed photo as it is, only aligning it with the
   surrounding scene.
   ```
3. **Settings used in testing**: LoRA strength 0.8, 25 steps, CFG 1, output 2048×1024.

## Difference from the base model

Qwen-Image-2.1 can fill the green without the LoRA. In our tests, the LoRA's main effect is on the
**left/right seam**: the two edges of the panorama join more cleanly.

## Limitations

- v0.1 is an intermediate checkpoint of a single training run. The seam still breaks on some scenes.
- People in the placed photos can come out stretched or distorted.
- Ordinary snapshots are harder to place than photos cut out of real panoramas.
- The training data is almost all realistic scenery. Other styles have not been tested.

## Training

- Trainer: AI-Toolkit (`qwen_image_2`). LoRA rank 32 / alpha 32, lr 1e-4, batch 4, 1,500 steps
  (about 1.7 epochs), AdamW8bit, text embeddings cached.
- Resolution: 1088×544 and 1408×704.
- Data: 3,452 input/target pairs made from 1,151 ERPs from public panorama and HDRI collections such as
  Poly Haven, ESO and Wikimedia Commons. Complex scenes (interiors, streets, buildings, people) were
  preferred.
- Pairs: 2–4 per panorama. 1–3 photos are cut out of the panorama as pinhole views and put back on a
  green canvas with the same projection code as Panorama Studio. In most pairs the position, roll and
  field of view are shifted slightly and the colors changed a little, so the model learns to absorb a
  rough placement. Every pair is rotated horizontally by a random amount, and one pair per panorama places
  a photo across the left/right edge.
- Captions: every pair starts with the trigger sentence. About 70% continue with a detailed instruction
  describing what fills the green.

## License

This LoRA is a derivative of Qwen-Image-2.1 and is released under the same
[Qwen Research License Agreement](https://huggingface.co/Qwen/Qwen-Image-2.1).
