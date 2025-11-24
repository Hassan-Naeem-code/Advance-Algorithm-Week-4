"""Simple helper to inspect dataset directory and report class counts.

Usage:
    python scripts/check_data.py --data-dir data/raw_subset
"""
import argparse
import os


def count_images(data_dir: str):
    if not os.path.exists(data_dir):
        print(f"Path does not exist: {data_dir}")
        return
    classes = [d for d in sorted(os.listdir(data_dir)) if os.path.isdir(os.path.join(data_dir, d))]
    if not classes:
        print(f"No class subfolders found under {data_dir}. Expected folders like 'NORMAL' and 'PNEUMONIA'.")
        return
    print(f"Found classes: {classes}")
    total = 0
    for c in classes:
        cls_dir = os.path.join(data_dir, c)
        files = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"  {c}: {len(files)} images")
        total += len(files)
    print(f"Total images: {total}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    return p.parse_args()


def main():
    args = parse_args()
    count_images(args.data_dir)


if __name__ == '__main__':
    main()
