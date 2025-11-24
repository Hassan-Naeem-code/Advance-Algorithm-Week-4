"""Entry point for training SVMs on image dataset.

Usage example:
    python src/main.py --data-dir data/raw --output-dir output --random-state 42
"""
import argparse
import os
import sys

# Ensure the src directory is on sys.path when running `python src/main.py`
if __package__ is None:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sklearn.model_selection import train_test_split

from train_eval import load_images_and_labels, train_and_tune, evaluate_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=str, required=True, help='Path to data/raw with class subfolders')
    p.add_argument('--output-dir', type=str, default='output')
    p.add_argument('--test-size', type=float, default=0.2)
    p.add_argument('--random-state', type=int, default=42)
    p.add_argument('--quick', action='store_true', help='Run a quick debug training (smaller grid, 3-fold CV)')
    return p.parse_args()


def main():
    args = parse_args()
    X, y, le = load_images_and_labels(args.data_dir)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.random_state
    )

    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

    grid, best_params = train_and_tune(X_train, y_train, random_state=args.random_state, quick=args.quick)
    print("Best params:", best_params)

    metrics = evaluate_model(grid.best_estimator_, X_test, y_test, label_encoder=le, output_dir=args.output_dir)
    print("Test metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == '__main__':
    main()
