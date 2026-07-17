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

# 图像搜索 Embedding 训练框架（LSC）

[English](./README.md) | [中文](./README_zh.md)

一个用于训练**图像检索 / 图搜 Embedding 模型**的分布式训练框架，基于大规模分类（LSC, Large-Scale Classification）与 margin 度量学习。它训练图像（以及图文）编码器，将商品/图像映射到统一的向量空间，使视觉或语义相似的对象在空间中彼此靠近。

代码库支持多种视觉骨干网络、多模态（图像 + 文本）训练，并通过 **Partial FC** 扩展到百万级别的分类类别。

> **数据与存储**
> 训练与评估数据均从本地 CSV、JSON 和图片路径加载。你只需提供自己的文件，详见[数据格式](#数据格式)。

---

## 特性

- **Margin 度量学习** —— `CombinedMarginLoss`，支持 ArcFace / CosFace / SphereFace 风格的 margin（`margin_list: [m1, m2, m3]`）。
- **Partial FC**（`PartialFC_V2`）—— 显存友好的分类头，每步只采样一部分类别中心，从而支持**百万级类别**训练。
- **多种骨干网络** —— ViT（ALBEF 变体）、ViT-Large、ConvNeXtV2、Swin、DINOv2，以及 6 通道（局部 + 全局）ViT。
- **多模态训练** —— 基于 BLIP 的图文预训练（`configs/v3/multimodal_blip`）。
- **分布式** —— 基于 `torchrun` 的 PyTorch DDP，支持 FP16、梯度累积、带 warmup 的多项式学习率调度。
- **配置驱动** —— 共享的 `base.yaml` 与各任务 YAML 配置合并生效。
- **检索评估** —— 离线 query/doc 检索指标（`utils/eval`）。

## 项目结构

```
.
├── train.py                     # 主入口（单图训练）
├── train_6channel.py            # 6 通道（局部 + 全局）训练入口
├── losses.py                    # CombinedMarginLoss（ArcFace/CosFace/SphereFace）
├── partial_fc_v2.py             # Partial FC 分类头
├── lr_scheduler.py              # 带 warmup 的多项式学习率
├── models/
│   ├── __init__.py              # get_model(name) 工厂
│   ├── vit_albef.py             # ViT 骨干（ALBEF 变体）
│   └── blip_models/             # BLIP 图文模型（med.py, vit.py, ...）
├── my_datasets/
│   ├── __init__.py              # get_dataloader(name, ...) 工厂
│   ├── csv_utils.py             # 带校验的本地训练 CSV 读取器
│   ├── datawise.py              # 逐样本图像数据集
│   ├── image_text.py            # 图像 + 文本数据集（多模态）
│   ├── local_global_v2.py       # 6 通道 局部+全局 数据集
│   └── lsc_v3_ori_img.py        # v3 原图数据集
├── utils/
│   ├── image_loader.py          # 本地图像加载器（ImageLoader）
│   ├── local_paths.py           # 本地路径校验工具
│   ├── eval/                    # 离线检索评估
│   └── utils_*.py               # 日志、回调、配置、分布式采样器
├── configs/
│   ├── base.yaml                # 基础配置（会合并进每个任务）
│   ├── local_debug.yaml         # 面向合成数据集的最小配置
│   ├── bert/bert_config.json    # BLIP 文本编码器的 BERT 配置
│   ├── v2/ , v3/                # 各训练任务配置
├── THIRD_PARTY_LICENSES/         # 随仓库分发的第三方许可证文本
├── tools/
│   ├── make_dummy_data.py       # 生成小型合成数据集
│   └── smoke_test.py            # CPU 端到端冒烟测试
├── SECURITY.md                   # 漏洞报告策略
└── scripts/
    ├── run_local.sh             # 本地单机调试
    └── run_multinode.sh         # 分布式多机启动模板
```

## 环境要求

- Python 3.10+
- PyTorch 2.10–2.13（正式训练推荐多卡 + CUDA）
- 完整依赖见 [`requirements.txt`](./requirements.txt)（timm、transformers 等）

```bash
pip install -r requirements.txt
```

> 请安装与你系统匹配的 CUDA 版 `torch`/`torchvision`，参见 [PyTorch 安装指南](https://pytorch.org/get-started/locally/)。

## 快速开始

无需任何外部数据，即可在一个小型合成数据集上跑通整条流程：

```bash
# 1. 生成小型合成数据集（图片 + train_list.csv），输出到 ./data
python tools/make_dummy_data.py --out data

# 2. 冒烟测试：确认所有模块可 import、可端到端运行（CPU 即可）
python tools/smoke_test.py --data-root data

# 3. 在合成数据上跑 1 个 epoch 的调试训练
bash scripts/run_local.sh
# （等价于：torchrun --nproc_per_node=1 train.py local_debug）
```

## 数据格式

训练数据由本地、带表头的 **CSV 文件**描述。通过 `train_file` 配置本地 CSV 路径，通过 `image_root` 配置本地图像目录。每个 `image` 或 `url` 值必须是**相对于 `image_root`** 的路径；URL、绝对路径和越过图像根目录的路径均会被拒绝。具体使用的列取决于数据集加载器：

| 列名       | 使用者                                     | 含义                                           |
|------------|--------------------------------------------|------------------------------------------------|
| `class_id` | 所有加载器                                 | 整数身份/类别标签                              |
| `image`    | `datawise`、`lsc_v3_ori_img`、`local_global_v2` | 相对本地图片路径                       |
| `url`      | `image_text`                               | 相对本地图片路径                               |
| `xyxy`     | `local_global_v2`（必填）；`lsc_v3_ori_img`、`image_text`（可选） | 裁剪框 `x1,y1,x2,y2` |
| `subject`  | `image_text`                               | 文本标题                                       |

`tools/make_dummy_data.py` 会写出包含以上全部列的 CSV，可作为可运行示例参考。

## 配置说明

配置均为普通 YAML。`configs/base.yaml` 保存默认值，`configs/v2/` 或 `configs/v3/` 下的每个任务配置覆盖其中一部分字段。运行时先加载 `base.yaml`，再用任务配置更新（见 `configs/__init__.py`）。

关键字段：

| 字段 | 含义 |
|------|------|
| `model` | 传给 `get_model()` 的骨干名称（如 `vit_base_512`、`convnextv2_base_256d`、`vit_base_dinov2_256d`、`blip`）|
| `dataset` | 传给 `get_dataloader()` 的数据集加载器名称（`datawise`、`image_text`、`local_global_v2`、`lsc_v3_ori_img`）|
| `train_file` | 本地训练 CSV 清单的路径 |
| `image_root` | CSV 中图片引用所在的本地目录 |
| `output` | checkpoint、日志、TensorBoard 的输出目录 |
| `embedding_size` | Embedding 维度 |
| `num_classes` | 分类类别数（可达百万级）|
| `sample_rate` | Partial FC 的类别采样率 |
| `margin_list` | `[m1, m2, m3]` 组合 margin 参数 |
| `pretrain` | 可选，用于初始化骨干的可信本地 checkpoint |
| `lr`、`batch_size`、`num_epoch`、`weight_decay`、`optimizer` | 常规训练超参 |

> 正式训练前，请将 `num_classes` 与 `num_image` 设置为与你的数据相匹配的值。随仓库附带的 `data/train_list.csv`、`data` 和 `./experiments/...` 路径均为**占位符**，请替换为你自己的本地数据与输出位置。

## 使用方法

### 本地 / 单机

```bash
# torchrun --nproc_per_node=<GPU数> train.py <配置名>
torchrun --nproc_per_node=1 train.py local_debug
```

`<配置名>` 是相对于 `configs/` 的配置路径，**不含** `.yaml` 后缀，例如 `v3/multimodal_blip/multimodal_v1`。

`train.py` 支持的参数：

- `config`（位置参数）—— 配置名
- `--save_to` —— 覆盖输出目录
- `--bs` —— 覆盖 batch size

### 分布式（多机）

`scripts/run_multinode.sh` 是使用 `torchrun` 的模板，依赖 `MASTER_ADDR` / `MASTER_PORT` / `WORLD_SIZE` / `RANK` 环境变量：

```bash
bash scripts/run_multinode.sh <每节点GPU数>
```

## 数据加载

所有数据集加载器均使用本地文件系统路径。`ImageLoader` 会在配置的 `image_root` 下解析每张图片，拒绝路径穿越，并在处理前检查解码后的图片尺寸。若数据位于对象存储或网络服务中，请先将其挂载或同步到本地目录，再将 `image_root` 指向该目录。

切勿在源码中硬编码密钥；请使用环境变量或密钥管理服务。`.env`、私钥、服务账号文件、checkpoint、生成数据和训练产物均已被 Git 忽略。

## 模型产物与实验追踪

- checkpoint 仅应从可信的本地来源加载。训练与评估路径使用仅加载张量的 checkpoint 方式，并要求使用受支持的 PyTorch 版本。
- 预训练骨干与 tokenizer 下载会禁用远程代码执行，并在支持时使用安全模型格式。使用前请审查每个模型产物的来源和许可证。
- 如需启用可选的 Weights & Biases 追踪，请在配置中设置 `using_wandb: True`，并通过 `WANDB_API_KEY` 或 `wandb login` 完成认证；不要将 token 写入 YAML 文件。

## 评估

`utils/eval/eval.py` 执行离线检索评估：编码 query 集与 doc 集，计算余弦相似度矩阵，取 top-k，并与 ground truth 比对打分。评估版本（`v1` 和 `v2`）在 `utils/eval/version.yaml` 中定义，其中每个路径都相对于显式传入的本地 `eval_data_root`：

```python
from utils.eval.eval import eval

metrics = eval(model, version="v1", eval_data_root="/path/to/eval_data")
```

评估清单中的图片路径必须为相对路径；绝对路径、URL 和越过配置的 query 或 doc 目录的路径均会被拒绝。

## 许可证

本项目基于 [MIT 许可证](./LICENSE) 发布。

它借鉴并改编了多个第三方开源项目的代码 —— 主要包括 **InsightFace**（Partial FC、margin 损失；MIT）、**BLIP** 与 **ALBEF**（`models/blip_models/`、`models/vit_albef.py`；BSD-3-Clause）、**timm**（Apache-2.0）以及 **Hugging Face Transformers**（Apache-2.0）。详细归属与许可证文本见 [`NOTICE`](./NOTICE) 和 [`THIRD_PARTY_LICENSES`](./THIRD_PARTY_LICENSES)。
