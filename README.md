# ADVANCED-ML-PLUS-PLUS

[![CI](https://github.com/afel6/advanced-ml-plus-plus/actions/workflows/ci.yml/badge.svg)](https://github.com/afel6/advanced-ml-plus-plus/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/afel6/advanced-ml-plus-plus/blob/main/Advanced_ML_Plus_Plus.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Code style: Ruff](https://img.shields.io/badge/linter-ruff-261230)

Portfolio-grade machine learning extension (COE305 deliverable 2 of 2, individual work by **Raouf**) exploring domain feature engineering, uncertainty quantification, calibration, digit-safe vision augmentation, Test-Time Augmentation (TTA), Grad-CAM explainability, and frozen-representation linear/nonlinear probing under a **strict zero-leakage, validation-only (no cross-validation) protocol**.

---

## Experimental Discipline

- **No cross-validation anywhere** — all model, hyperparameter, and threshold selections use the held-out **validation** split only.
- **Fit-on-train-only preprocessing** — scalers, imputers, class weights, and image normalization statistics never touch validation or test data (`FitOnTrainPreprocessor`, verified by automated leakage tests).
- **Identical 60/20/20 splits (`seed = 42`)** — stratified on class labels (Dry Bean, Ionosphere, MNIST 10k subsample) and target quintiles (Concrete) for fair comparison with `standard-ml`.
- **Single test evaluation** — test splits are evaluated once at the end; negative/neutral results are reported honestly.

---

## Results Summary

> **Status:** Pending Google Colab T4 execution (and `standard-ml` external reference metrics). Run the notebook via the **Open In Colab** badge above to populate `results/` and `figures/`.

| Task | Dataset | Advanced Methods | Val Metric | Test Metric |
| :--- | :--- | :--- | :---: | :---: |
| **1. Dry Bean ANN+** | UCI 602 (13,611×16, 7 classes) | Morphological ratios, label smoothing, class weights, 3-seed ensemble, perm. importance, ECE | Pending Colab run | Pending Colab run |
| **2. Concrete ANN+** | UCI 165 (1,030×8, MPa) | Mix-ratio domain features, `log1p(Age)`, Huber loss, 3-seed spread intervals, residual diagnostics | Pending Colab run | Pending Colab run |
| **3. Ionosphere SVM+** | UCI 52 (351×34, binary) | `class_weight='balanced'`, val threshold tuning (Youden's $J$), perm. importance, Wilson 95% CIs | Pending Colab run | Pending Colab run |
| **4. MNIST CNN+** | Stratified 10k (6k/2k/2k) | Digit-safe affine aug (no flips), Mixup + LS, 5-shift TTA, Grad-CAM, ECE, efficiency table | Pending Colab run | Pending Colab run |
| **5. Frozen-Feature+** | Same MNIST 10k splits | Frozen CNN+ 128-d embeddings + ANN / SVM / RF / bonus Logistic Regression heads | Pending Colab run | Pending Colab run |

---

## How to Run in Google Colab (T4 GPU, < 15 min)

1. Click the **Open In Colab** badge at the top of this README (or upload `Advanced_ML_Plus_Plus.ipynb` manually to [colab.research.google.com](https://colab.research.google.com/)).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run **Runtime → Run all**. Cell 1 automatically clones this repository into the Colab VM, installs `ucimlrepo`, and executes all 6 tasks end-to-end.
4. Download the executed `Advanced_ML_Plus_Plus.ipynb` along with the generated `figures/` and `results/` CSVs back into this repo and update the summary tables in `REPORT.md` and `README.md`.

---

## Repository Structure

```text
advanced-ml-plus-plus/
├── .github/workflows/ci.yml      # Ruff lint + pytest + notebook-structure validation
├── src/advanced_ml/
│   ├── splits.py                 # Deterministic 60/20/20 stratified & quintile splits
│   ├── features.py               # Dry Bean & Concrete feature engineers + FitOnTrainPreprocessor
│   ├── metrics.py                # ECE, Wilson CI, threshold tuning, ensemble intervals, perm. importance
│   └── models.py                 # TabularMLP, MNISTConvNet, digit-safe aug, Mixup, TTA, Grad-CAM
├── tests/
│   ├── test_splits.py
│   ├── test_no_leakage_and_features.py
│   ├── test_methods_and_metrics.py
│   └── test_notebook_validity.py # Enforces nbformat v4, syntax, no-CV, and separation rules
├── Advanced_ML_Plus_Plus.ipynb   # Report-style Colab notebook (all 6 tasks)
├── REPORT.md                     # Full technical report & standard-vs-advanced comparison table
├── figures/                      # Generated plots from Colab execution
├── results/                      # Generated CSV metric tables from Colab execution
├── pyproject.toml
└── requirements.txt
```

---

## Local Verification & Reproducibility

```bash
python -m pip install -r requirements.txt
ruff check src tests
pytest
```

All random number generators (`random`, `numpy`, `torch`) are seeded deterministically via `advanced_ml.splits.set_seed(42)` (and `[42, 102, 202]` for 3-seed ensembles).
