---
license: cc-by-4.0
task_categories:
  - image-to-image
tags:
  - qwen-image-2.1
  - lora
  - multiple-angles
  - camera-control
  - dome-objaverse
size_categories:
  - 10K<n<100K
---
# Qwen-Image-2.1 Multiple-Angles training pairs — v2

**16,670** image-edit pairs in 18 parquet shards
(columns: `input_png`, `target_png`, `caption`, `source`).

v2 expands [v1](https://huggingface.co/datasets/akhaliq/qwen21-multiple-angles-train-v1)
(5,028 pairs, 2,514 objects) on the axis v1 was weakest: subject diversity, especially
characters and creatures.

| Source | Shards | Objects | Pairs | License |
|---|---|---|---|---|
| [zeyuanyin/Dome-Objaverse](https://huggingface.co/datasets/zeyuanyin/Dome-Objaverse) 48-view dome renders, category-filtered toward characters/creatures via Cap3D captions | `train-0000{0-9}` | 4,688 | 9,376 | renders CC-BY-4.0 (source meshes carry their own licenses — see Dome-Objaverse README) |
| [Linzhan/Objaverse-XL-Rigged-Animated-Renders](https://huggingface.co/datasets/Linzhan/Objaverse-XL-Rigged-Animated-Renders) rest-pose grids of rigged characters/creatures, **filtered to permissive upstream licenses** (CC-BY / CC-BY-SA / CC0 / public domain only, verified per-asset via allenai/objaverse metadata) | `train-0002{0-3}` | ~1,986 | 3,952 | per-asset, filtered permissive |
| Dome objects composited on **real Unsplash backgrounds** + background-reconstruction pairs (v2.1 lever: the synthetic-studio domain gap) | `train-0003{0-3}` | 1,114 | 3,342 | backgrounds: Unsplash license |

**The v2 LoRA trained on the first two sources (13,328 pairs)** — the real-background
shards landed while training was underway and are reserved for a future v2.1. See
`manifest.json` for the exact per-source layout and training-subset mapping.

Caption format (unchanged from v1, trigger `<mva>`):
`<mva> {azimuth}, {elevation}[ close-up]` — 12 azimuths × 30°, elevations
eye-level/elevated/high-angle/top-down, `close-up` = 62% center crop.

Input = front view composited on a light-grey studio background (RGB 211,211,211);
targets = other views at labeled camera poses. Linzhan pairs are eye-level front →
back / right-side views from the rest-pose grids (front/back on the top row, left/right below).

Rejects: 1,512 dome objects (quality filters), ~5,387 Linzhan assets
(non-permissive or unverifiable license), grids failing variance checks.
