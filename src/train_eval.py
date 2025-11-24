"""Training and evaluation routines for SVM experiments.

This module provides functions to load data, build pipelines, run GridSearchCV,
and evaluate on a held-out test set producing metrics and plots.
"""
from typing import Tuple, Dict
import os

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    RocCurveDisplay,
)
import joblib

# When running `python src/main.py` we add src/ to sys.path so absolute imports work
from features import HOGTransformer, load_image_paths, read_image


def load_images_and_labels(data_dir: str, classes: list = None) -> Tuple[list, np.ndarray]:
    paths, labels = load_image_paths(data_dir, classes)
    if len(paths) == 0:
        raise ValueError(f"No image files found under '{data_dir}'. Ensure the folder contains class subfolders with images (e.g. '{data_dir}/NORMAL/*.png').")
    images = [read_image(p, as_gray=True) for p in paths]
    le = LabelEncoder()
    y = le.fit_transform(labels)
    return images, y, le


def build_search_pipeline(hog_params: dict = None) -> Pipeline:
    if hog_params is None:
        hog_params = {}
    pipeline = Pipeline([
        ('hog', HOGTransformer(**hog_params)),
        ('scaler', StandardScaler()),
        ('clf', SVC(probability=True))
    ])
    return pipeline


def get_param_grid(quick: bool = False) -> dict:
    """Return parameter grid. If quick=True return a much smaller grid for fast debugging."""
    if quick:
        return [
            {
                'clf__kernel': ['linear'],
                'clf__C': [1]
            },
            {
                'clf__kernel': ['rbf'],
                'clf__C': [1],
                'clf__gamma': ['scale']
            }
        ]

    # Full grid includes parameters for kernel-specific choices under clf__*
    param_grid = [
        {
            'clf__kernel': ['linear'],
            'clf__C': [0.1, 1, 10]
        },
        {
            'clf__kernel': ['rbf'],
            'clf__C': [0.1, 1, 10],
            'clf__gamma': ['scale', 'auto', 0.01, 0.1]
        },
        {
            'clf__kernel': ['poly'],
            'clf__C': [0.1, 1, 10],
            'clf__degree': [2, 3],
            'clf__gamma': ['scale', 'auto']
        }
    ]
    return param_grid


def train_and_tune(X, y, random_state: int = 42, n_jobs: int = -1, quick: bool = False) -> Tuple[GridSearchCV, dict]:
    pipeline = build_search_pipeline()
    n_splits = 3 if quick else 5
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    param_grid = get_param_grid(quick=quick)
    grid = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring='f1_macro',
        n_jobs=n_jobs,
        verbose=2,
        refit=True
    )
    grid.fit(X, y)
    return grid, grid.best_params_


def evaluate_model(model, X_test, y_test, label_encoder=None, output_dir: str = None) -> Dict:
    y_pred = model.predict(X_test)
    y_score = None
    try:
        y_score = model.predict_proba(X_test)
    except Exception:
        try:
            y_score = model.decision_function(X_test)
        except Exception:
            y_score = None

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision_macro': precision_score(y_test, y_pred, average='macro', zero_division=0),
        'recall_macro': recall_score(y_test, y_pred, average='macro', zero_division=0),
        'f1_macro': f1_score(y_test, y_pred, average='macro', zero_division=0),
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }

    # ROC-AUC for multi-class (ovr) if probabilities available
    if y_score is not None:
        try:
            metrics['roc_auc_ovr'] = roc_auc_score(y_test, y_score, multi_class='ovr')
        except Exception:
            pass

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        joblib.dump(model, os.path.join(output_dir, 'best_model.joblib'))

    return metrics
