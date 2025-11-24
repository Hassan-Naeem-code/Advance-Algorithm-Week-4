"""Image preprocessing and HOG feature transformer.

This module provides a scikit-learn compatible transformer for converting
image arrays into HOG feature vectors. Designed to be used inside a Pipeline
so scaling and CV don't leak data.
"""
from typing import List, Tuple

import numpy as np
from skimage import color, feature, transform, io
from sklearn.base import BaseEstimator, TransformerMixin


def read_image(path: str, as_gray: bool = True, resize_shape: Tuple[int, int] = (128, 128)) -> np.ndarray:
    img = io.imread(path)
    if img.ndim == 3 and as_gray:
        img = color.rgb2gray(img)
    if resize_shape is not None:
        img = transform.resize(img, resize_shape, anti_aliasing=True)
    return img


class HOGTransformer(BaseEstimator, TransformerMixin):
    """Transform a list/array of images (ndarray) into HOG feature vectors.

    Parameters
    - orientations: number of orientation bins for HOG
    - pixels_per_cell: size (y, x) of a cell in pixels
    - cells_per_block: number of cells in each block
    - resize_shape: shape to resize images to (h, w)
    """

    def __init__(self, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), resize_shape=(128, 128)):
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block
        self.resize_shape = resize_shape

    def fit(self, X, y=None):
        return self

    def _image_to_hog(self, img: np.ndarray) -> np.ndarray:
        if img.ndim == 3:
            img = color.rgb2gray(img)
        if self.resize_shape is not None:
            img = transform.resize(img, self.resize_shape, anti_aliasing=True)
        hog_vec = feature.hog(
            img,
            orientations=self.orientations,
            pixels_per_cell=self.pixels_per_cell,
            cells_per_block=self.cells_per_block,
            block_norm='L2-Hys',
            feature_vector=True,
        )
        return hog_vec

    def transform(self, X, y=None):
        # Accept X as list of image arrays or file paths
        features = []
        for xi in X:
            if isinstance(xi, str):
                img = read_image(xi, as_gray=True, resize_shape=self.resize_shape)
            else:
                img = xi
            features.append(self._image_to_hog(img))
        return np.vstack(features)


def load_image_paths(data_dir: str, classes: List[str] = None) -> Tuple[List[str], List[str]]:
    """Return lists of image file paths and labels.

    Expects `data_dir` to contain subfolders for each class.
    """
    import os

    if classes is None:
        classes = [d for d in sorted(os.listdir(data_dir)) if os.path.isdir(os.path.join(data_dir, d))]
    paths, labels = [], []
    for cls in classes:
        cls_dir = os.path.join(data_dir, cls)
        for fname in sorted(os.listdir(cls_dir)):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                paths.append(os.path.join(cls_dir, fname))
                labels.append(cls)
    return paths, labels
