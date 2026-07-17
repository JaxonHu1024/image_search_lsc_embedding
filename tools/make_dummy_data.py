#!/usr/bin/env python3
"""Generate a tiny synthetic dataset so the training/eval code can run out of the box.

Creates random RGB images plus a ``train_list.csv`` that the ``datawise``,
``lsc_v3_ori_img`` and ``local_global_v2`` loaders can read. Point a config's
``train_file`` at the generated CSV and set ``image_root`` to the output
directory (both default to ``data/`` here).

Usage:
    python tools/make_dummy_data.py --out data --num-classes 8 --per-class 4
"""
import argparse
import csv
import os
import random

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description="Generate a tiny synthetic dataset.")
    parser.add_argument("--out", default="data", help="output directory")
    parser.add_argument("--num-classes", type=int, default=8)
    parser.add_argument("--per-class", type=int, default=4)
    parser.add_argument("--size", type=int, default=256, help="image side length in pixels")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)

    rows = []
    for class_id in range(args.num_classes):
        base = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        for j in range(args.per_class):
            img = Image.new("RGB", (args.size, args.size), base)
            # add a little per-sample noise so images are not identical
            px = img.load()
            for _ in range(args.size * 4):
                x, y = random.randrange(args.size), random.randrange(args.size)
                px[x, y] = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))

            rel_path = os.path.join("images", f"c{class_id}_{j}.jpg")
            img.save(os.path.join(args.out, rel_path))

            # bounding box covering the central region (for datasets that crop)
            box = f"{args.size // 8},{args.size // 8},{args.size * 7 // 8},{args.size * 7 // 8}"
            rows.append({
                "class_id": class_id,
                "image": rel_path,
                "url": rel_path,
                "xyxy": box,
                "subject": f"synthetic class {class_id} sample {j}",
            })

    csv_path = os.path.join(args.out, "train_list.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class_id", "image", "url", "xyxy", "subject"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} samples across {args.num_classes} classes.")
    print(f"  images: {img_dir}")
    print(f"  list:   {csv_path}")
    print(f"Set image_root: {args.out} in the training config.")


if __name__ == "__main__":
    main()
