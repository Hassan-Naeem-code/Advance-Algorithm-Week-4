# Week 4 — SVMs for Image Classification (Chest X‑Ray Pneumonia)

Concise project code and instructions for the Week 4 assignment. This repository implements a HOG + SVM pipeline (scikit-learn) for binary classification of chest X‑ray images (NORMAL vs PNEUMONIA).

Quick status
- Code, scripts, and experiments are implemented in `src/` and `scripts/`.
- Sampled dataset (used for experiments) lives in `data/raw_subset`.
- Trained model and metrics are in `output_full/` and visualizations are in `figures/`.

Quick Start (zsh)
1) Create a virtual environment and install dependencies:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

2) Kaggle API token (two options)
- Option A — create `~/.kaggle/kaggle.json` (persistent): copy your token into a file with the form
```json
{"username": "<your_kaggle_username>", "key": "<your_token>"}
```
and `chmod 600 ~/.kaggle/kaggle.json`.
- Option B — export token in the shell (temporary):
```bash
export KAGGLE_API_TOKEN="<your_token>"
```

3) Download the dataset (example slug used in this project):
```bash
mkdir -p data/raw
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data/raw --unzip
```
If the dataset requires accepting terms, open the dataset page on Kaggle and accept the terms before retrying the CLI download.

4) (Optional) Create a balanced sampled subset for fast experiments (example: 1000 per class):
```bash
python scripts/prepare_dataset.py --source data/raw/chest_xray/chest_xray/train --dest data/raw_subset --per-class 1000 --random-state 42
```

5) Train & evaluate
- Quick (debug) run (faster grid & 3-fold CV):
```bash
python src/main.py --data-dir data/raw_subset --output-dir output_debug --quick --random-state 42
```
- Full run (longer):
```bash
python src/main.py --data-dir data/raw_subset --output-dir output_full --random-state 42
```

6) Save metrics reproducibly
```bash
python scripts/save_metrics.py --model output_full/best_model.joblib --data-dir data/raw_subset --output-dir output_full --random-state 42
```

7) Generate figures (confusion matrix, ROC):
```bash
python src/plot_results.py --data-dir data/raw_subset --model output_full/best_model.joblib --output figures --random-state 42
```

Where output files are written
- `output_full/best_model.joblib` — trained model
- `output_full/metrics.json` — evaluation metrics (JSON)
- `figures/` — confusion matrix & ROC images

Repository layout
```
<repo-root>/
  README.md
  REPORT.md
  requirements.txt
  .gitignore
  src/                # main code (features, training, evaluation, plotting)
  scripts/            # dataset helpers and reproducibility utilities
  data/raw/           # raw downloaded dataset (ignored by git)
  data/raw_subset/    # sampled subset used for experiments (ignored by git)
  output_full/        # saved model + metrics
  figures/            # saved figures
```

# Week 4 — SVMs for Image Classification (Chest X-Ray Pneumonia)

This repository contains a reproducible project scaffold for the Week 4 assignment: applying SVMs to an image-classification problem. I selected the Chest X-Ray Pneumonia dataset (publicly available on Kaggle) as a medically relevant dataset proxy.

Dataset (selected): Chest X-Ray Images (Pneumonia)
- Source: Kaggle — "Chest X-Ray Images (Pneumonia)" (cite in APA in the final PPT)
- Notes: binary classification (Normal vs Pneumonia). I will use a curated, balanced subset (recommended 200–1,000 images total) and organize into `data/raw/<class>/`.

Repository layout
```
<repo-root>/
  README.md
  requirements.txt
  .gitignore
  src/
    main.py
    features.py
    train_eval.py
  data/
    raw/<class>/...
  figures/
```

Quick start
1. Create and activate a virtual environment (zsh):
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Place your dataset in `data/raw/<class>/` with two folders `NORMAL/` and `PNEUMONIA/` (or equivalent class names).

3. Run training (example):
```bash
python src/main.py --data-dir data/raw --output-dir output --random-state 42
```

Files
- `src/features.py`: image loading and HOG feature transformer (scikit-learn compatible).
- `src/train_eval.py`: training, GridSearchCV tuning, evaluation metrics and plots.
- `src/main.py`: command-line entry point tying everything together.

Citation / License
- Dataset license: follow Kaggle dataset terms. Cite dataset in APA in the PPT.

Next steps
- Download dataset, create a balanced subset, then run `src/main.py` to train and evaluate SVMs.

