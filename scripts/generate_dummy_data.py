"""Generate a small synthetic two-class dataset for quick testing.

Creates two folders (`NORMAL` and `PNEUMONIA`) under the destination directory
and writes simple grayscale PNG images with different textures so HOG features
can be extracted and the pipeline can run end-to-end.

Usage:
    python scripts/generate_dummy_data.py --dest data/raw_subset --per-class 100
"""
import argparse
import os
import numpy as np
from skimage import io
from skimage.draw import disk


def make_normal_image(size=(128, 128)):
    # smooth gradient with a bright circle
    img = np.tile(np.linspace(0.2, 0.8, size[1]), (size[0], 1))
    rr, cc = disk((size[0]//2, size[1]//2), min(size)//4, shape=size)
    img[rr, cc] = img[rr, cc] + 0.2
    img = np.clip(img, 0, 1)
    return (img * 255).astype(np.uint8)


def make_pneumonia_image(size=(128, 128)):
    # add random blobs / speckle texture
    rng = np.random.default_rng()
    img = rng.normal(loc=0.5, scale=0.12, size=size)
    # add a few darker blobs
    for _ in range(5):
        r = rng.integers(10, size[0]-10)
        c = rng.integers(10, size[1]-10)
        rr, cc = disk((r, c), rng.integers(5, 15), shape=size)
        img[rr, cc] -= rng.uniform(0.2, 0.4)
    img = np.clip(img, 0, 1)
    return (img * 255).astype(np.uint8)


def generate(dest: str, per_class: int = 100):
    classes = ['NORMAL', 'PNEUMONIA']
    for cls in classes:
        out_dir = os.path.join(dest, cls)
        os.makedirs(out_dir, exist_ok=True)
    for i in range(per_class):
        nimg = make_normal_image()
        pimg = make_pneumonia_image()
        io.imsave(os.path.join(dest, 'NORMAL', f'normal_{i:04d}.png'), nimg)
        io.imsave(os.path.join(dest, 'PNEUMONIA', f'pneu_{i:04d}.png'), pimg)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dest', required=True, help='Destination folder for generated data')
    p.add_argument('--per-class', type=int, default=100)
    return p.parse_args()


def main():
    args = parse_args()
    generate(args.dest, per_class=args.per_class)
    print(f"Generated {args.per_class} images per class under {args.dest}")


if __name__ == '__main__':
    main()
