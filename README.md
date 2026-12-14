# ADVANCED-ML-PLUS-PLUS

[![CI](https://github.com/afel6/advanced-ml-plus-plus/actions/workflows/ci.yml/badge.svg)](https://github.com/afel6/advanced-ml-plus-plus/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/afel6/advanced-ml-plus-plus/blob/main/Advanced_ML_Plus_Plus.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Code style: Ruff](https://img.shields.io/badge/linter-ruff-261230)

Portfolio-grade machine learning extension (COE305 deliverable 2 of 2, individual work by **Mohamed bendardf**, ID `229912053`) exploring domain feature engineering, uncertainty quantification, calibration (ECE), digit-safe vision augmentation, Test-Time Augmentation (TTA), Grad-CAM explainability, and frozen-representation probing under a **strict zero-leakage, validation-only (no cross-validation) protocol**.

---

## Experimental Discipline

- **No cross-validation anywhere** — all architecture, loss, hyperparameter, and threshold selections use the held-out **validation** split only.
- **Fit-on-train-only preprocessing** — scalers, imputers, class weights, and image normalization statistics never touch validation or test data (`FitOnTrainPreprocessor`, verified by automated leakage tests).
- **Identical 60/20/20 splits (`seed = 42`)** — stratified on class labels (Dry Bean, Ionosphere, MNIST 10k subsample) and target quintiles (Concrete).
- **Single test evaluation** — test splits are evaluated once at the end; negative and neutral findings are reported honestly.

---

## Real Colab T4 Results Summary (`374.7 s` / `6.24 min` total runtime)

Executed end-to-end on Google Colab **Tesla T4 GPU** (`PyTorch 2.14.1+cu130`, `Python 3.13.18`). All outputs are committed in `Advanced_ML_Plus_Plus.ipynb`, `results/`, and `figures/`.

| Task | Dataset | Winning Validation Config | Validation Metric | Test Metric |
| :--- | :--- | :--- | :---: | :---: |
| **1. Dry Bean ANN+** | UCI 602 (13,611×16 → 22) | 3-Seed Ensemble (`ANN+_128_64_CE`) | Acc `0.9379`, Macro-F1 `0.9464`, ECE `0.0118` | **Acc `0.9251`, Macro-F1 `0.9363`, ECE `0.0138`** |
| **2. Concrete ANN+** | UCI 165 (1,030×8 → 16) | 3-Seed Ensemble (`ANN+_128_128_64_Huber5`) | RMSE `4.964 MPa`, R² `0.9077` | **RMSE `4.175 MPa`, R² `0.9360`, Cov `96.6%` (val-cal)** |
| **3. Ionosphere SVM+** | UCI 52 (351×34, binary) | `RBF-SVM (C=0.5, scale, balanced)` | BalAcc `0.9489`, Acc `0.9571` | **Acc `0.9859` `[0.924, 0.998]`, BalAcc `0.9800`** |
| **4. MNIST CNN+** | Stratified 10k (6k/2k/2k) | `CNN+_Aug_LS0.05` (140,778 params) | Acc `0.9930`, ECE `0.0465` | **Std Acc `0.9905`, TTA `0.9900`, ECE `0.0425`** |
| **5. Frozen-Feature+** | Same MNIST 10k splits | 128-d Frozen `CNN+` Embeddings | Val-Selected: RBF-SVM (`0.9945`) | **Val-Sel SVM `0.9890`** *(pre-specified heads: ANN & LogReg `0.9900`, RF `0.9885`)* |

### Key Honest Takeaways (Including vs. `standard-ml` Reference)
- **What helped:** Civil-engineering mix ratios + `log1p(Age)` + Huber loss (`δ = 5`) improved Concrete test RMSE (`4.175` vs. `4.238 MPa` standard) and R² (`0.9360` vs. `0.9341`); balanced RBF-SVM (`C=0.5`) reached `0.9859` test accuracy on Ionosphere (vs. `0.9437` standard, though Wilson 95% CIs overlap at $n_{\text{test}}=71$); digit-safe augmentation + label smoothing improved MNIST test accuracy (`0.9905` vs. `0.9895` standard); a `0.68 s` Logistic Regression probe on frozen CNN+ features matched `0.9900` test accuracy.
- **What did not help:** Dry Bean ANN+ trailed `standard-ml` slightly on test (`0.9251` vs. `0.9266`) while achieving tight calibration (`ECE = 0.0138`); label smoothing degraded Dry Bean ECE (`0.0134 → 0.0538+`); raw 3-seed spread under-covered Concrete targets (`33.0%`) until recalibrated on validation (`96.6%`); Mixup (`α = 0.2`) and 5-shift TTA did not beat single-pass `CNN+_Aug_LS0.05` on MNIST test accuracy.

---

## How to Run in Google Colab (T4 GPU, ~6.2 min)

1. Click the **Open In Colab** badge above (or upload `Advanced_ML_Plus_Plus.ipynb` + `src/` to Google Colab).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run **Runtime → Run all** to reproduce all 6 tasks, 7 figures (`figures/`), and 14 CSV tables (`results/`).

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
├── Advanced_ML_Plus_Plus.ipynb   # Executed Colab T4 notebook with all outputs
├── REPORT.md                     # Full technical report (no repo links)
├── REPORT.pdf                    # Compiled PDF report with embedded figures & tables
├── figures/                      # 7 PNG plots from the real Colab T4 run
├── results/                      # 14 CSV tables from the real Colab T4 run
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
