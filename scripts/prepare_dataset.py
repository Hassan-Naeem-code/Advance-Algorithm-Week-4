"""Prepare a balanced subset from the downloaded Chest X-Ray dataset.

Usage:
    python scripts/prepare_dataset.py --source data/raw/chest_xray --dest data/raw_subset --per-class 500

The script searches all subfolders under `--source` for images inside class folders
(e.g. `train/NORMAL`, `train/PNEUMONIA`, `val/...`, `test/...`) and copies a random
sample of `--per-class` images per class into `--dest/<class>/`.
"""
import argparse
import os
import random
import shutil
from typing import List


def gather_class_images(source: str, classes: List[str]) -> dict:
    images = {c: [] for c in classes}
    for root, _, files in os.walk(source):
        parts = os.path.normpath(root).split(os.path.sep)
        # if the class folder is part of the path
        for c in classes:
            if c in parts:
                for f in files:
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        images[c].append(os.path.join(root, f))
                break
    return images


def sample_and_copy(images: dict, dest: str, per_class: int, seed: int = 42):
    random.seed(seed)
    os.makedirs(dest, exist_ok=True)
    for cls, paths in images.items():
        cls_dest = os.path.join(dest, cls)
        os.makedirs(cls_dest, exist_ok=True)
        n_available = len(paths)
        n_take = min(per_class, n_available)
        sampled = random.sample(paths, n_take) if n_take > 0 else []
        for src in sampled:
            shutil.copy2(src, os.path.join(cls_dest, os.path.basename(src)))
        print(f"Class '{cls}': available={n_available}, copied={n_take} -> {cls_dest}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True, help='Path to the extracted Kaggle dataset (e.g. data/raw/chest_xray)')
    p.add_argument('--dest', required=True, help='Destination directory for sampled subset (e.g. data/raw_subset)')
    p.add_argument('--classes', nargs='+', default=['NORMAL', 'PNEUMONIA'], help='Class folder names to include')
    p.add_argument('--per-class', type=int, default=500, help='Number of images to copy per class')
    p.add_argument('--random-state', type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    images = gather_class_images(args.source, args.classes)
    for c, paths in images.items():
        print(f"Found {len(paths)} images for class '{c}' in source")
    sample_and_copy(images, args.dest, args.per_class, seed=args.random_state)


if __name__ == '__main__':
    main()
