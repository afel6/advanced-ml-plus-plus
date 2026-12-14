# ADVANCED-ML-PLUS-PLUS

[![CI](https://github.com/afel6/advanced-ml-plus-plus/actions/workflows/ci.yml/badge.svg)](https://github.com/afel6/advanced-ml-plus-plus/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/afel6/advanced-ml-plus-plus/blob/main/Advanced_ML_Plus_Plus.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Code style: Ruff](https://img.shields.io/badge/linter-ruff-261230)

Complete COE305 Assignment II Core **plus** Beyond-the-Requirements (`+`) machine learning study (individual work by **Abdalraouf Alkabir**, ID `2309015482`) executed end-to-end on Google Colab **Tesla T4 GPU** (`567.7 s` / `9.46 min`) under a **strict zero-leakage, validation-only (zero cross-validation) protocol**.

---

## Core Assignment II + Beyond-the-Requirements Summary (Colab T4)

| Task | Core Assignment II (Val-Selected → Test) | Beyond-the-Requirements (`+`) (Val-Selected → Test) |
| :--- | :--- | :--- |
| **1A. Dry Bean (UCI 602)** | `ANN 5` (Tanh): **Test Acc `0.9266`, Macro-F1 `0.9364`** | 3-Seed `ANN+` (22 eng. feats): **Test Acc `0.9251`, Macro-F1 `0.9363`, ECE `0.0138`** |
| **1B. Concrete (UCI 165)** | `ANN 5` (Tanh): **Test RMSE `4.869 MPa`, MAE `3.542`, R² `0.9129`** | 3-Seed `ANN+` (16 eng. feats, Huber `δ=5`): **Test RMSE `4.192 MPa`, R² `0.9355`, Split-Conformal Cov `97.6%` (`W=20.80 MPa`)** |
| **2. Ionosphere (UCI 52)** | `RBF (C=1, scale)`: **Test Acc `0.9577`** (`PCA n=20`: **`0.9718`**) | `rbf_C0.5_cwbalanced`: **Test Acc `0.9859` `[0.924, 0.998]`, BalAcc `0.9800`** |
| **3A. MNIST 10k CNN** | `CNN 2` `(16,32,64)`: **Test Acc `0.9590`** (`28,106` params) | `CNN+_Aug_LS0.05` (`140,778` params): **Test Acc `0.9905` (Std) / `0.9900` (TTA), ECE `0.0425`** |
| **3B. Frozen-Feature Heads** | Core `CNN 2` (`64`-d): Val-Sel `RBF-SVM` **`0.9685`** *(pre-spec `ANN(128,64)` `0.9700`, `RF` `0.9480`)* | Bonus `CNN+` (`128`-d): Val-Sel `RBF-SVM` **`0.9890`** *(pre-spec `ANN` & `0.14 s` `LogReg` `0.9900`, `RF` `0.9885`)* |

---

## Two Self-Contained Submission Files (`submission/`)

1. **`submission/Advanced_ML_Plus_Plus.ipynb`** — Executed on Google Colab Tesla T4 (`10/10` code cells sequentially numbered `1..10`, all outputs and plots embedded, self-contained Cell 1 Colab bootstrap).
2. **`submission/REPORT.pdf`** — Standalone report with cover page (`Abdalraouf Alkabir`, `2309015482`, `[INSERT_ACTUAL_SECTION_BEFORE_EXPORT]`), 100% Assignment II compliance matrix, all Core + Bonus tables (including Macro Precision & Macro Recall) and 10 embedded figures, exact split-conformal analysis, honest negative results, and zero repo/HTTP links.

---

## Local Verification

```bash
python -m pip install -r requirements.txt
ruff check src tests
pytest
```
