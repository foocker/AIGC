---
dataset_info:
  features:
  - name: are_different
    dtype: bool
  - name: best_image_uid
    dtype: string
  - name: caption
    dtype: string
  - name: created_at
    dtype: timestamp[ns]
  - name: has_label
    dtype: bool
  - name: image_0_uid
    dtype: string
  - name: image_0_url
    dtype: string
  - name: image_1_uid
    dtype: string
  - name: image_1_url
    dtype: string
  - name: jpg_0
    dtype: binary
  - name: jpg_1
    dtype: binary
  - name: label_0
    dtype: float64
  - name: label_1
    dtype: float64
  - name: model_0
    dtype: string
  - name: model_1
    dtype: string
  - name: ranking_id
    dtype: int64
  - name: user_id
    dtype: int64
  - name: num_example_per_prompt
    dtype: int64
  - name: __index_level_0__
    dtype: int64
  splits:
  - name: train
    num_bytes: 193273338802
    num_examples: 583747
  - name: validation
    num_bytes: 5638295249
    num_examples: 17439
  - name: test
    num_bytes: 4621428929
    num_examples: 14073
  - name: validation_unique
    num_bytes: 178723392
    num_examples: 500
  - name: test_unique
    num_bytes: 178099641
    num_examples: 500
  download_size: 202289409202
  dataset_size: 203889886013
---
# Dataset Card for "pickapic_v1"

[More Information needed](https://github.com/huggingface/datasets/blob/main/CONTRIBUTING.md#how-to-contribute-to-the-dataset-cards)