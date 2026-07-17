#!/usr/bin/env python3
"""CPU smoke test for the local training framework.

This does NOT train a model. It verifies that every module imports cleanly and
the core pieces run end to end on synthetic data:

  1. import all core modules,
  2. build a DataLoader over the synthetic dataset and fetch a batch,
  3. run a forward pass through a backbone from ``get_model``,
  4. run ``CombinedMarginLoss`` on the resulting logits.

``PartialFC_V2`` is CUDA/distributed-only, so it is exercised only when a GPU
is available; otherwise that step is skipped with a note.

Usage:
    python tools/make_dummy_data.py --out data
    python tools/smoke_test.py --data-root data
"""
import argparse
import os
import sys

# make the repo root importable when run as ``python tools/smoke_test.py``
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader


def check_imports():
    print("[1/4] importing core modules ...")
    import utils.image_loader            # noqa: F401
    import my_datasets               # noqa: F401
    import my_datasets.datawise      # noqa: F401
    import my_datasets.image_text    # noqa: F401
    import my_datasets.local_global_v2  # noqa: F401
    import my_datasets.lsc_v3_ori_img    # noqa: F401
    import models                    # noqa: F401
    import losses                    # noqa: F401
    import lr_scheduler              # noqa: F401
    import utils.eval.eval           # noqa: F401
    print("      ok")


def check_datasets(csv_path, image_root):
    print("[2/4] building every dataset + fetching samples ...")
    from my_datasets.datawise import ImageDataset
    from my_datasets.image_text import ImageTextDataset
    from my_datasets.local_global_v2 import LocalGlobalDataset
    from my_datasets.lsc_v3_ori_img import OriImageDataset

    dataset = ImageDataset(csv_path, image_root=image_root, local_rank=0)
    loader = DataLoader(dataset, batch_size=4, num_workers=0, drop_last=True)
    images, labels = next(iter(loader))
    image_text_sample = ImageTextDataset(
        csv_path,
        image_root=image_root,
        local_rank=0,
    )[0]
    local_global_sample = LocalGlobalDataset(
        csv_path,
        image_root=image_root,
        local_rank=0,
    )[0]
    original_image_sample = OriImageDataset(
        csv_path,
        image_root=image_root,
        local_rank=0,
    )[0]
    print(f"      datawise: {tuple(images.shape)}, labels: {tuple(labels.shape)}")
    print(
        "      image_text: "
        f"{tuple(image_text_sample[0].shape)}, text={image_text_sample[1]!r}"
    )
    print(f"      local_global_v2: {tuple(local_global_sample[0].shape)}")
    print(f"      lsc_v3_ori_img: {tuple(original_image_sample[0].shape)}")
    return images, labels


def check_forward(images):
    print("[3/4] backbone forward pass ...")
    from models import get_model
    model = get_model("vit_base_512").eval()
    with torch.no_grad():
        feats = model(images)
    print(f"      embeddings: {tuple(feats.shape)}")
    return feats


def check_margin_loss():
    print("[4/4] CombinedMarginLoss ...")
    from losses import CombinedMarginLoss
    margin = CombinedMarginLoss(64, 1.0, 0.3, 0.2, 0)
    logits = torch.randn(4, 16)
    labels = torch.randint(0, 16, (4,))
    out = margin(logits, labels)
    print(f"      logits out: {tuple(out.shape)}")

    if torch.cuda.is_available():
        print("      CUDA available -> exercising PartialFC_V2 ...")
        from torch import distributed
        from partial_fc_v2 import PartialFC_V2
        if not distributed.is_initialized():
            distributed.init_process_group(
                backend="nccl", init_method="tcp://127.0.0.1:12599", rank=0, world_size=1)
        pfc = PartialFC_V2(margin, embedding_size=512, num_classes=16, sample_rate=1.0).cuda()
        emb = torch.randn(4, 512).cuda()
        lbl = torch.randint(0, 16, (4,)).cuda()
        loss = pfc(emb, lbl)
        print(f"      partial-fc loss: {loss.item():.4f}")
    else:
        print("      (no CUDA -> PartialFC_V2 skipped; it is GPU/distributed-only)")


def main():
    parser = argparse.ArgumentParser(description="Run a CPU smoke test on a local synthetic dataset.")
    parser.add_argument("--data-root", default="data", help="local directory produced by make_dummy_data.py")
    args = parser.parse_args()

    data_root = os.path.abspath(args.data_root)
    csv_path = os.path.join(data_root, "train_list.csv")
    if not os.path.isfile(csv_path):
        sys.exit(f"missing {csv_path}; run: python tools/make_dummy_data.py --out {data_root}")

    check_imports()
    images, _ = check_datasets(csv_path, data_root)
    check_forward(images)
    check_margin_loss()
    print("\nSmoke test passed.")


if __name__ == "__main__":
    main()
