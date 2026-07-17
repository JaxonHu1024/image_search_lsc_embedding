---
license: mit
library_name: pytorch
tags:
  - image-retrieval
  - image-search
  - metric-learning
  - arcface
  - partial-fc
  - vision-transformer
pipeline_tag: image-feature-extraction
---

# Image Search Embedding (LSC)

[English](./README.md) | [中文](./README_zh.md)

A distributed training framework for **image retrieval / image-search embedding models**, based on large-scale classification (LSC) with margin-based metric learning. It trains image (and image-text) encoders that map products/images into a shared embedding space so that visually or semantically similar items are close together.

The codebase supports many vision backbones, multimodal (image + text) training, and scales to millions of identity classes via **Partial FC**.

> **Data and storage**
> Training and evaluation data are loaded from local CSV, JSON, and image
> paths. You bring your own files — see
> [Data format](#data-format).

---

## Features

- **Margin-based metric learning** — `CombinedMarginLoss` supporting ArcFace / CosFace / SphereFace style margins (`margin_list: [m1, m2, m3]`).
- **Partial FC** (`PartialFC_V2`) — memory-efficient classification head that samples a subset of class centers each step, enabling training with **millions of classes**.
- **Many backbones** — ViT (ALBEF-style), ViT-Large, ConvNeXtV2, Swin, DINOv2, and 6-channel (local+global) ViT.
- **Multimodal training** — BLIP-based image-text pretraining (`configs/v3/multimodal_blip`).
- **Distributed** — PyTorch DDP via `torchrun`, FP16, gradient accumulation, polynomial LR schedule with warmup.
- **Config-driven** — a shared `base.yaml` merged with per-job YAML configs.
- **Retrieval evaluation** — offline query/doc retrieval metrics (`utils/eval`).

## Project structure

```
.
├── train.py                     # Main entry (single-image training)
├── train_6channel.py            # Entry for 6-channel (local+global) training
├── losses.py                    # CombinedMarginLoss (ArcFace/CosFace/SphereFace)
├── partial_fc_v2.py             # Partial FC classification head
├── lr_scheduler.py              # Polynomial LR with warmup
├── models/
│   ├── __init__.py              # get_model(name) factory
│   ├── vit_albef.py             # ViT backbone (ALBEF variant)
│   └── blip_models/             # BLIP image-text model (med.py, vit.py, ...)
├── my_datasets/
│   ├── __init__.py              # get_dataloader(name, ...) factory
│   ├── csv_utils.py             # Validated local training-CSV reader
│   ├── datawise.py              # Sample-wise image dataset
│   ├── image_text.py            # Image + text dataset (multimodal)
│   ├── local_global_v2.py       # 6-channel local+global dataset
│   └── lsc_v3_ori_img.py        # v3 original-image dataset
├── utils/
│   ├── image_loader.py          # Local image loader (ImageLoader)
│   ├── local_paths.py           # Local-path validation helpers
│   ├── eval/                    # Offline retrieval evaluation
│   └── utils_*.py               # Logging, callbacks, config, distributed sampler
├── configs/
│   ├── base.yaml                # Base config (merged into every job)
│   ├── local_debug.yaml         # Minimal config for the synthetic dataset
│   ├── bert/bert_config.json    # BERT config for the BLIP text encoder
│   ├── v2/ , v3/                # Per-job training configs
├── THIRD_PARTY_LICENSES/         # License texts for redistributed source
├── tools/
│   ├── make_dummy_data.py       # Generate a tiny synthetic dataset
│   └── smoke_test.py            # CPU end-to-end sanity check
├── SECURITY.md                  # Vulnerability reporting policy
└── scripts/
    ├── run_local.sh             # Local single-node debug run
    └── run_multinode.sh         # Distributed multi-node launch template
```

## Requirements

- Python 3.10+
- PyTorch 2.10–2.13 (multi-GPU with CUDA recommended for real training)
- See [`requirements.txt`](./requirements.txt) for the full list (timm, transformers, etc.)

```bash
pip install -r requirements.txt
```

> Install a CUDA-enabled build of `torch`/`torchvision` that matches your system; see the [PyTorch install guide](https://pytorch.org/get-started/locally/).

## Quickstart

Try the whole pipeline on a tiny synthetic dataset — no external data required:

```bash
# 1. generate a small synthetic dataset (images + train_list.csv) under ./data
python tools/make_dummy_data.py --out data

# 2. sanity-check that everything imports and runs end to end (CPU is fine)
python tools/smoke_test.py --data-root data

# 3. run a 1-epoch debug training job on the synthetic data
bash scripts/run_local.sh
# (equivalent to: torchrun --nproc_per_node=1 train.py local_debug)
```

## Data format

Training data is described by a local **CSV file** with a header row. Configure
the local CSV path with `train_file` and the local image directory with
`image_root`. Each `image` or `url` value must be a path **relative to
`image_root`**. URLs, absolute paths, and paths that escape the image root are
rejected.

| Column     | Used by                                   | Meaning                                           |
|------------|-------------------------------------------|---------------------------------------------------|
| `class_id` | all loaders                               | integer identity/class label                      |
| `image`    | `datawise`, `lsc_v3_ori_img`, `local_global_v2` | relative local image path               |
| `url`      | `image_text`                              | relative local image path                         |
| `xyxy`     | `local_global_v2` (required); `lsc_v3_ori_img`, `image_text` (optional) | crop box `x1,y1,x2,y2` |
| `subject`  | `image_text`                              | text caption                                      |

`tools/make_dummy_data.py` writes a CSV with all of these columns so you can
inspect a working example.

## Configuration

Configs are plain YAML. `configs/base.yaml` holds defaults and each job config under `configs/v2/` or `configs/v3/` overrides a subset. At runtime `base.yaml` is loaded first and then updated with the job config (see `configs/__init__.py`).

Key fields:

| Field | Meaning |
|-------|---------|
| `model` | Backbone name passed to `get_model()` (e.g. `vit_base_512`, `convnextv2_base_256d`, `vit_base_dinov2_256d`, `blip`) |
| `dataset` | Dataset loader name passed to `get_dataloader()` (`datawise`, `image_text`, `local_global_v2`, `lsc_v3_ori_img`) |
| `train_file` | Local path to the training CSV list |
| `image_root` | Local directory containing the images referenced by the CSV |
| `output` | Output directory for checkpoints, logs, TensorBoard |
| `embedding_size` | Embedding dimension |
| `num_classes` | Number of identity classes (can be in the millions) |
| `sample_rate` | Partial FC class sampling rate |
| `margin_list` | `[m1, m2, m3]` combined-margin parameters |
| `pretrain` | Optional, trusted local checkpoint to initialize the backbone from |
| `lr`, `batch_size`, `num_epoch`, `weight_decay`, `optimizer` | Standard training hyper-parameters |

> Set `num_classes` and `num_image` to match your data before production
> training. Paths such as `data/train_list.csv`, `data`, and
> `./experiments/...` are placeholders — point them at your own local data and
> output locations.

## Usage

### Local / single-node

```bash
# torchrun --nproc_per_node=<num_gpus> train.py <config_name>
torchrun --nproc_per_node=1 train.py local_debug
```

The `<config_name>` is the config path relative to `configs/` **without** the `.yaml` extension, e.g. `v3/multimodal_blip/multimodal_v1`.

`train.py` accepts:

- `config` (positional) — config name
- `--save_to` — override the output directory
- `--bs` — override the batch size

### Distributed (multi-node)

`scripts/run_multinode.sh` is a template using `torchrun` with `MASTER_ADDR` / `MASTER_PORT` / `WORLD_SIZE` / `RANK` environment variables:

```bash
bash scripts/run_multinode.sh <gpus_per_node>
```

## Data loading

All dataset loaders use local filesystem paths. `ImageLoader` resolves each
image beneath the configured `image_root`, rejects path traversal, and checks
decoded image dimensions before processing. If your data resides in object
storage or a network service, mount or synchronize it to a local directory
before training and point `image_root` there.

Never hardcode secrets in source; use environment variables or a secret
manager. `.env`, private keys, service-account files, checkpoints, generated
data, and training outputs are git-ignored.

## Model artifacts and experiment tracking

- Load checkpoints only from trusted local sources. The training and evaluation
  paths use tensor-only checkpoint loading and require a supported PyTorch
  release.
- Pretrained backbone and tokenizer downloads disable remote-code execution and
  use safe model formats where supported. Review the source and license of
  every artifact before use.
- To enable optional Weights & Biases tracking, set `using_wandb: True` in your
  config and authenticate with `WANDB_API_KEY` or `wandb login`. Do not place
  tokens in YAML files.

## Evaluation

`utils/eval/eval.py` runs offline retrieval evaluation. It encodes a query set
and a doc set, computes a cosine-similarity matrix, takes top-k, and scores
against ground truth. Evaluation versions (`v1` and `v2`) are defined in
`utils/eval/version.yaml`; every listed path is relative to the explicit local
`eval_data_root` argument:

```python
from utils.eval.eval import eval

metrics = eval(model, version="v1", eval_data_root="/path/to/eval_data")
```

The evaluation lists must contain relative image paths. Absolute paths, URLs,
and paths that escape the configured query or document directory are rejected.

## License

This project is released under the [MIT License](./LICENSE).

It incorporates and adapts code from several third-party open-source projects — notably **InsightFace** (Partial FC, margin losses; MIT), **BLIP** and **ALBEF** (`models/blip_models/`, `models/vit_albef.py`; BSD-3-Clause), **timm** (Apache-2.0), and **Hugging Face Transformers** (Apache-2.0). See [`NOTICE`](./NOTICE) and [`THIRD_PARTY_LICENSES`](./THIRD_PARTY_LICENSES) for attribution and license texts.
