# Project Report — SVM + HOG for Chest X-Ray Pneumonia Classification

This report summarizes the approach, dataset, experiments, and results for the Week 4 assignment (SVM image classification) using the Chest X‑Ray Pneumonia dataset.

**Dataset**
- Source: Kaggle — paultimothymooney/chest-xray-pneumonia
- Raw files downloaded to: `data/raw/chest_xray/chest_xray`
- Sampled subset used for experiments: `data/raw_subset` (1000 NORMAL, 1000 PNEUMONIA sampled from `train`)

**Preprocessing & Features**
- Images converted to grayscale and resized to 128x128 for feature extraction.
- Feature extractor: HOG (Histogram of Oriented Gradients) implemented in `src/features.py` as `HOGTransformer`.

**Model & Training**
- Classifier: Support Vector Machine (scikit-learn `SVC`) inside a `Pipeline`: `HOGTransformer` → `StandardScaler` → `SVC(probability=True)`.
- Hyperparameter search: `GridSearchCV` over kernels (linear, rbf) and `C`/`gamma` values.
- Quick (debug) experiments use a reduced grid and 3-fold CV; full experiments use a larger grid and 5-fold CV.
- Train/test split: stratified split with `test_size=0.2`, `random_state=42`.

**Results (on `data/raw_subset`, full training run)**

Metrics saved at `output_full/metrics.json`.

- Accuracy: 0.975
- Precision (macro): 0.9750883428736749
- Recall (macro): 0.975
- F1 (macro): 0.9749988377558874
- Confusion matrix:

```
[[216, 4],
 [  7, 213]]
```

**Artifacts produced**
- Trained model: `output_full/best_model.joblib`
- Metrics JSON: `output_full/metrics.json`
- Figures: `figures/confusion_matrix.png`, `figures/roc_curve.png` (also under `figures/full/`)
- Scripts: `src/main.py`, `src/train_eval.py`, `src/features.py`, `src/plot_results.py` and helpers in `scripts/`.

**How to reproduce**
1. Create a Python environment (recommended: Python 3.11). Example using a project venv:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
2. Place Kaggle credentials in `~/.kaggle/kaggle.json` and download the dataset (see README).
3. Sample a balanced subset (example):
```bash
python scripts/prepare_dataset.py --source data/raw/chest_xray/chest_xray/train --dest data/raw_subset --per-class 1000 --random-state 42
```
4. Run full training and evaluation:
```bash
python src/main.py --data-dir data/raw_subset --output-dir output_full --random-state 42
```
5. Save metrics reproducibly (script added):
```bash
python scripts/save_metrics.py --model output_full/best_model.joblib --data-dir data/raw_subset --output-dir output_full --random-state 42
```
6. Generate figures:
```bash
python src/plot_results.py --data-dir data/raw_subset --model output_full/best_model.joblib --output figures --random-state 42
```

**Limitations & Future Work**
- The HOG + SVM pipeline is lightweight and interpretable but may underperform deep CNNs on raw chest X‑rays.
- Future improvements:
  - Train a CNN (transfer learning with ResNet/ConvNet) for better performance.
  - Add data augmentation (rotation, translation) and more robust cross-validation.
  - Calibrate classifier probabilities and produce per-class ROC/AUC.
  - Report confidence intervals for metrics using bootstrapping.

**Contact / Notes**
- Scripts and code are in `src/` and `scripts/`. If you'd like, I can also auto-generate a slide deck from the figures.
