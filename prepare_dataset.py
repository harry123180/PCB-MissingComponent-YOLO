# -*- coding: utf-8 -*-
"""Split a folder-per-class PCB image dataset into YOLO classification
train/val splits.

The raw dataset is proprietary production-line imagery and is NOT included
in this repository. Point --src at your own local copy, organized as one
sub-folder per class, before running this script.
"""
import argparse
import random
import shutil
from pathlib import Path

CLASS_MAP = {
    "complete": "complete",
    "missing_component": "missing_component",
    "missing_green_board": "missing_green_board",
    "missing_blue_board": "missing_blue_board",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True,
                         help="path to raw dataset, one sub-folder per class")
    parser.add_argument("--dst", type=Path, default=Path("dataset"),
                         help="output path for the YOLO train/val split")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    if args.dst.exists():
        shutil.rmtree(args.dst)

    summary = {}
    for src_name, class_name in CLASS_MAP.items():
        src_dir = args.src / src_name
        images = sorted(src_dir.glob("*.jpg"))
        random.shuffle(images)
        n_val = max(1, int(len(images) * args.val_ratio))
        val_images = images[:n_val]
        train_images = images[n_val:]

        for split, imgs in [("train", train_images), ("val", val_images)]:
            out_dir = args.dst / split / class_name
            out_dir.mkdir(parents=True, exist_ok=True)
            for img in imgs:
                shutil.copy2(img, out_dir / img.name)

        summary[class_name] = {
            "total": len(images),
            "train": len(train_images),
            "val": len(val_images),
        }

    for k, v in summary.items():
        print(k, v)
    print("Dataset prepared at:", args.dst)


if __name__ == "__main__":
    main()
