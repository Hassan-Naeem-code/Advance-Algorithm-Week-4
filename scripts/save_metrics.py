#!/usr/bin/env python3
"""Save evaluation metrics for a trained model to a JSON file.

Usage:
  python scripts/save_metrics.py --model output_full/best_model.joblib --data-dir data/raw_subset --output-dir output_full
"""
import argparse
import json
import os
import sys


def make_importable_src():
    # Ensure the sibling `src/` directory is importable when running this script from the repo root.
    here = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.normpath(os.path.join(here, '..', 'src'))
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, help='Path to saved model joblib')
    p.add_argument('--data-dir', required=True, help='Path to dataset with class subfolders')
    p.add_argument('--output-dir', default='output', help='Where to write metrics.json')
    p.add_argument('--test-size', type=float, default=0.2)
    p.add_argument('--random-state', type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    make_importable_src()

    import joblib
    from sklearn.model_selection import train_test_split

    # local imports from project
    from train_eval import load_images_and_labels, evaluate_model

    X, y, le = load_images_and_labels(args.data_dir)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.random_state
    )

    model = joblib.load(args.model)
    metrics = evaluate_model(model, X_test, y_test, label_encoder=le, output_dir=args.output_dir)

    # Convert numpy arrays to lists for JSON
    try:
        import numpy as _np
        for k, v in list(metrics.items()):
            if isinstance(v, _np.ndarray):
                metrics[k] = v.tolist()
    except Exception:
        pass

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, 'metrics.json')
    with open(out_path, 'w') as fh:
        json.dump(metrics, fh, indent=2)

    print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()
