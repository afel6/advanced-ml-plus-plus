# Reliable Prediction Lab

[![CI](https://github.com/afel6/reliable-prediction-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/afel6/reliable-prediction-lab/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/afel6/reliable-prediction-lab/blob/main/Advanced_ML_Plus_Plus.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Code style: Ruff](https://img.shields.io/badge/linter-ruff-261230)

## Overview

**Reliable Prediction Lab** is a zero-leakage machine learning benchmark and reliability study across four distinct real-world domains. Every experiment follows a locked single-split evaluation discipline (**60/20/20 stratified splits at `seed = 42`**, **zero cross-validation**, **fit-on-train-only preprocessing**, **validation-only selection**, and a **single final test evaluation**), pairing controlled neural, kernel, and convolutional baselines with a clearly separated **Beyond-Baseline Reliability Layer** (domain feature engineering, calibration, finite-sample split-conformal uncertainty intervals, validation thresholding, ensembling, Grad-CAM explainability, and latency profiling).

All experiments were executed end-to-end on a **Google Colab Tesla T4 GPU** (`567.7 s` / `9.46 min`). Neutral and negative findings are reported candidly alongside positive gains.

---

## Problem Domains

1. **Agricultural Morphology (Dry Bean, UCI 602, DOI `10.24432/C50S4B`):** 13,611 × 16 geometric measurements across 7 dry-bean varieties (stratified 60/20/20). Tests tabular MLP depth/width/activation/dropout sensitivity, scale-invariant morphological ratio features, and multiclass probability calibration.
2. **Concrete Materials Strength (Concrete Compressive Strength, UCI 165, DOI `10.24432/C5PK67`):** 1,030 × 8 civil-engineering mix compositions and curing age predicting compressive strength in MPa (quintile-stratified 60/20/20). Tests nonlinear regression stability, Abrams' water/cement domain features, Huber robustness, and predictive uncertainty intervals.
3. **Ionosphere Radar Signals (Ionosphere, UCI 52, DOI `10.24432/C5W01B`):** 351 × 34 high-frequency phased-array radar returns (binary, stratified 60/20/20). Tests kernel geometry (Linear, Polynomial deg 2/3, RBF, Sigmoid), RBF `(C, gamma)` margin/smoothness control, train-only Feature Selection & PCA, and small-sample Wilson confidence intervals ($n_{\text{test}} = 71$).
4. **Handwritten Digits (MNIST 10k Stratified Subsample):** 10,000 × 28×28 grayscale digits sampled deterministically from the 60k pool (`seed = 42`, split 6,000 / 2,000 / 2,000). Tests scratch CNN depth vs. width before Global Average Pooling, frozen-representation probing (ANN, RBF-SVM, Random Forest, Logistic Regression), digit-safe affine augmentation, Mixup, Test-Time Augmentation, and Grad-CAM saliency.

---

## Reliability Methods

- **Probability Calibration (ECE & Reliability Diagrams):** 15-bin Expected Calibration Error quantifying confidence alignment and exposing label-smoothing under-confidence trade-offs.
- **Uncertainty Intervals (Raw Ensemble Spread vs. Exact Split-Conformal):** Contrasts raw 3-seed epistemic spread (`±1.96σ`) against finite-sample split-conformal intervals calibrated strictly on validation residuals ($\lceil (n_{\text{val}} + 1)(1 - \alpha) \rceil / n_{\text{val}}$ at $\alpha = 0.05$).
- **Validation Thresholding & Small-Sample Bounds:** Sweeps SVM decision margins strictly on validation (Youden's $J$ sensitivity/specificity curve) paired with exact Wilson 95% confidence intervals.
- **Deep Ensembling:** 3-seed ensembles (`[42, 102, 202]`) reducing optimization variance on tabular classification and regression.
- **Explainability:** Model-agnostic validation permutation importance for tabular/kernel models, convolutional feature-map visualization, and Grad-CAM spatial saliency for correct and misclassified digits.
- **Efficiency Profiling:** Parameter counts, wall-clock training time, and per-sample inference latency (`ms/sample`) comparing single-pass CNN inference, 5-shift TTA, and sub-second frozen linear probes.

---

## Baseline vs. Beyond Results

All models were selected strictly on **validation** and evaluated **once on test** (single 60/20/20 split, `seed = 42`):

| Domain / Task | Baseline (Val-Selected → Test) | Beyond-Baseline Reliability Layer (Val-Selected → Test) |
| :--- | :--- | :--- |
| **Agricultural Morphology (Dry Bean)** | `ANN 5` (Tanh): **Test Acc `0.9266`**, Macro P/R/F1 `0.9382`/`0.9348`/`0.9364` | 3-Seed `ANN+` (22 eng. feats): **Test Acc `0.9251`**, Macro-F1 `0.9363`, **ECE `0.0138`** |
| **Concrete Materials Strength** | `ANN 5` (Tanh): **Test RMSE `4.869 MPa`**, MAE `3.542`, R² `0.9129` | 3-Seed `ANN+` (16 eng. feats, Huber `δ=5`): **Test RMSE `4.192 MPa`**, R² `0.9355`, **Split-Conformal Cov `97.6%` (`W=20.80 MPa`)** |
| **Ionosphere Radar Signals** | `RBF (C=1, scale)`: **Test Acc `0.9577`** (`PCA n=20`: **`0.9718`**, Macro-F1 `0.9685`) | `rbf_C0.5_cwbalanced`: **Test Acc `0.9859` `[0.924, 0.998]`**, Macro P/R/F1 `0.9894`/`0.9800`/`0.9844` |
| **Handwritten Digits (CNN)** | `CNN 2` `(16,32,64)` (`28,106` params): **Test Acc `0.9590`**, Macro-F1 `0.9589` | `CNN+_Aug_LS0.05` (`140,778` params): **Test Acc `0.9905`** (`0.031 ms/sample`) vs. TTA `0.9900` (`0.131 ms/sample`), ECE `0.0425` |
| **Frozen-Feature Probing** | `CNN 2` GAP (`64`-d): Val-Sel `RBF-SVM` **`0.9685`** *(pre-spec `ANN(128,64)` `0.9700`, `RF` `0.9480`)* | `CNN+` (`128`-d): Val-Sel `RBF-SVM` **`0.9890`** *(pre-spec `ANN` & `0.82 s` `LogReg` `0.9900`, `RF` `0.9885`)* |

---

## Repository Structure

```text
├── .github/workflows/ci.yml      # Ruff lint + pytest + notebook & SPEC_LOCK validation
├── src/advanced_ml/
│   ├── splits.py                 # Deterministic 60/20/20 stratified & quintile splits
│   ├── features.py               # Row-wise domain feature engineers + FitOnTrainPreprocessor
│   ├── metrics.py                # ECE, Wilson CI, split-conformal intervals, thresholding, perm. importance
│   └── models.py                 # CoreTabularMLP (ANN 1-6), CoreScratchCNN (CNN 1-3), TabularMLP, MNISTConvNet, TTA, Grad-CAM
├── tests/                        # 20+ pytest unit, leakage, SPEC_LOCK, and notebook-integrity tests
├── Advanced_ML_Plus_Plus.ipynb   # Executed Colab T4 notebook (10/10 cells, outputs embedded, self-contained bootstrap)
├── REPORT.md / REPORT.pdf        # Full standalone technical report (14 pages, 10 embedded figures)
├── figures/                      # 10 PNG plots from the Colab T4 execution
├── results/                      # 22 CSV metric tables from the Colab T4 execution
├── submission/                   # Ready-to-submit copy of Advanced_ML_Plus_Plus.ipynb + REPORT.pdf
├── pyproject.toml
└── requirements.txt
```

---

## How to Run (Google Colab)

1. Click the **Open In Colab** badge at the top of this README (or upload `Advanced_ML_Plus_Plus.ipynb` directly to Google Colab).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run **Runtime → Run all**. Cell 1 includes a self-contained bootstrap that materializes `src/advanced_ml/` automatically and installs `ucimlrepo` if needed; the full baseline + beyond-baseline suite finishes in ~9.5 minutes on a T4 GPU.

---

## Reproducibility

```bash
python -m pip install -r requirements.txt
ruff check src tests
pytest
```

All random generators (`random`, `numpy`, `torch`) are deterministically seeded (`seed = 42`, ensembles `[42, 102, 202]`), and automated tests verify zero train/validation/test preprocessing leakage, zero cross-validation usage, exact model parameter counts, and sequential notebook execution.

---

## Author

**Abdalraouf Alkabir**
