"""Load a trained pipeline and produce confusion matrix and ROC curve figures.

Usage:
    python src/plot_results.py --data-dir data/raw_subset --model output_debug/best_model.joblib --output figures --random-state 42
"""
import argparse
import os
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, RocCurveDisplay

from train_eval import load_images_and_labels


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    p.add_argument('--model', required=True, help='Path to saved model joblib')
    p.add_argument('--output', default='figures')
    p.add_argument('--test-size', type=float, default=0.2)
    p.add_argument('--random-state', type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    X, y, le = load_images_and_labels(args.data_dir)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.random_state
    )

    model = joblib.load(args.model)

    # Predictions
    y_pred = model.predict(X_test)

    os.makedirs(args.output, exist_ok=True)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.inverse_transform(np.unique(y)))
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap='Blues', values_format='d')
    ax.set_title('Confusion Matrix')
    fig.tight_layout()
    fig_path = os.path.join(args.output, 'confusion_matrix.png')
    fig.savefig(fig_path)
    plt.close(fig)
    print(f"Saved confusion matrix to {fig_path}")

    # ROC curve (binary)
    try:
        y_score = model.predict_proba(X_test)
        if y_score.ndim == 2 and y_score.shape[1] == 2:
            fpr, tpr, _ = roc_curve(y_test, y_score[:, 1])
            roc_auc = auc(fpr, tpr)
            fig2, ax2 = plt.subplots(figsize=(6, 5))
            ax2.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}')
            ax2.plot([0, 1], [0, 1], 'k--', linewidth=0.6)
            ax2.set_xlabel('False Positive Rate')
            ax2.set_ylabel('True Positive Rate')
            ax2.set_title('ROC Curve')
            ax2.legend(loc='lower right')
            fig2.tight_layout()
            roc_path = os.path.join(args.output, 'roc_curve.png')
            fig2.savefig(roc_path)
            plt.close(fig2)
            print(f"Saved ROC curve to {roc_path}")
        else:
            print('ROC plotting: model.probabilities shape not binary, skipping ROC plot.')
    except Exception as e:
        print('Could not compute ROC curve:', e)


if __name__ == '__main__':
    main()
