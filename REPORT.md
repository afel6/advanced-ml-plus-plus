# ADVANCED-ML-PLUS-PLUS — Technical Report

**Author:** Raouf (individual work, COE305 portfolio extension)  
**Deliverable:** 2 of 2 (standalone repository `advanced-ml-plus-plus`, strictly separated from `standard-ml`)  
**Execution Status:** Implementation, unit tests, and notebook structure verified; **final empirical metrics pending Google Colab T4 execution** (programmatic Colab access was unavailable; per protocol, no local silent training or fabricated results were substituted).

---

## 1. Pre-Specified Experimental Protocol

To guarantee an honest, apples-to-apples comparison against standard course baselines, every design decision is locked **before** inspecting test performance:

1. **Zero Cross-Validation:** No $k$-fold CV, stratified CV, `GridSearchCV`, or CV-based probability calibration (`CalibratedClassifierCV`) is used anywhere. All architecture, loss, hyperparameter, and decision-threshold selections occur strictly on the **validation** split.
2. **Fit-on-Train-Only Preprocessing:** Imputers, `StandardScaler`, class weights, and image normalization means/standard deviations are fitted exclusively on the **training** split (`FitOnTrainPreprocessor` in `src/advanced_ml/features.py`, verified by automated leakage tests in `tests/test_no_leakage_and_features.py`).
3. **Single Test Evaluation:** Each task's **test** split is evaluated once at the end after all modeling choices are frozen.
4. **Optimization:** Neural models use `Adam` + `ReduceLROnPlateau` monitoring validation loss/RMSE.
5. **Honest Reporting:** Neutral or negative gains from advanced methods (e.g., calibration degradation under class weighting or threshold variance on small samples) are reported verbatim without cherry-picking.

### Datasets & Identical 60/20/20 Splits (`seed = 42`)

| Task | Dataset | Source / DOI | Shape & Target | Split Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **1. Dry Bean ANN+** | Dry Bean | UCI 602 (`10.24432/C50S4B`) | 13,611 × 16, 7 classes | Stratified 60/20/20 |
| **2. Concrete ANN+** | Concrete Compressive Strength | UCI 165 (`10.24432/C5PK67`) | 1,030 × 8, continuous (MPa) | Quintile-stratified 60/20/20 |
| **3. Ionosphere SVM+** | Ionosphere | UCI 52 (`10.24432/C5W01B`) | 351 × 34, binary (`g`/`b`) | Stratified 60/20/20 |
| **4. MNIST CNN+** | MNIST (10k subsample) | `torchvision.datasets.MNIST` | 10,000 × 28×28, 10 classes (stratified from 60k pool, seed 42) | Stratified 60/20/20 (6k / 2k / 2k) |
| **5. Frozen-Feature+** | MNIST (10k subsample) | Same 60/20/20 splits as Task 4 | 128-d frozen CNN+ embeddings | Exact same 6k / 2k / 2k |

---

## 2. Pre-Specified Advanced Methodology

### Task 1 — Dry Bean ANN+
- **Morphological Ratio Features (row-wise, zero leakage):**
  - Isoperimetric quotient: $\text{Area} / (\text{Perimeter}^2 + \varepsilon)$
  - Convexity deficit: $(\text{ConvexArea} - \text{Area}) / (\text{ConvexArea} + \varepsilon)$
  - Axis aspect check: $\text{MajorAxisLength} / (\text{MinorAxisLength} + \varepsilon)$
  - Equivalent diameter ratios: $\text{EquivDiameter} / (\text{MajorAxisLength} + \varepsilon)$, $\text{Perimeter} / (\text{EquivDiameter} + \varepsilon)$
  - Log-scale area: $\log(1 + \text{Area})$
- **Regularization & Imbalance:** Validation ablation comparing standard cross-entropy, label smoothing ($\epsilon = 0.05$), train-only inverse-frequency class weights, and combined `(128, 64)` vs `(256, 128, 64)` MLPs.
- **3-Seed Ensemble & Diagnostics:** Train 3 independent seeds (`42, 102, 202`) of the validation winner, average predicted probabilities, compute validation permutation importance (`n_repeats = 10`), reliability diagram, and Expected Calibration Error:
  $$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \left| \text{acc}(B_m) - \text{conf}(B_m) \right| \quad (M = 15)$$

### Task 2 — Concrete ANN+
- **Civil-Engineering Domain Features (row-wise):** `Total_Binder` ($\text{Cement} + \text{Slag} + \text{FlyAsh}$), `Water_Cement_Ratio`, `Water_Binder_Ratio`, `Total_Aggregate`, `Fine_to_Coarse_Agg_Ratio`, `Aggregate_to_Binder_Ratio`, `Superplasticizer_to_Binder_Ratio`, and $\log(1 + \text{Age})$ (capturing logarithmic hydration curing dynamics).
- **Huber Loss:** Compare MSE against Huber loss ($\delta \in \{5.0, 8.0\}$ MPa) to reduce sensitivity to high-residual outliers while preserving smooth quadratic gradients near zero.
- **3-Seed Ensemble Prediction Intervals:** Report both raw epistemic spread $\hat{\mu} \pm 1.96\,\hat{\sigma}_{\text{ens}}$ and a validation-calibrated multiplier $\hat{\mu} \pm k_{\text{val},0.95}\,\hat{\sigma}_{\text{ens}}$ (conformal-style scaling fitted strictly on validation residuals) evaluated for empirical coverage and mean width on test.
- **Residual Diagnostics:** Stratify test residuals by curing age (`1–7d`, `8–28d`, `29–90d`, `91–365d`) and strength range (`<20`, `20–40`, `40–60`, `>60` MPa).

### Task 3 — Ionosphere SVM+
- **Class Weighting:** Compare `class_weight=None` vs `class_weight='balanced'` across RBF and Linear kernels on validation balanced accuracy.
- **Validation Decision-Threshold Tuning:** Sweep the SVM `decision_function` margin on validation to plot the sensitivity/specificity trade-off curve and select $t^* = \arg\max_t (\text{Sensitivity}(t) + \text{Specificity}(t) - 1)$ (Youden's $J$). No CV-based calibration is used.
- **Permutation Importance & Small-Sample Uncertainty:** Compute validation permutation importance (`n_repeats = 20`) and exact Wilson 95% confidence intervals on test accuracy, sensitivity, and specificity:
  $$\frac{\hat{p} + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}} \quad (z = 1.96)$$
  With $n_{\text{test}} = 71$ ($\approx 25$ negative radar returns), each misclassified negative sample moves specificity by $\approx 4$ percentage points, making Wilson intervals essential to avoid over-interpreting small differences.

### Task 4 — MNIST CNN+
- **Backbone:** Compact 3-stage `MNISTConvNet` (32 → 64 → 128 channels, BatchNorm, ReLU, Global Average Pooling) exposing 128-d embeddings and `last_conv` for Grad-CAM.
- **Digit-Safe Augmentation:** Random affine transforms (rotation $\pm 12^\circ$, translation $\pm 10\%$, scale $0.9\text{–}1.1$) with **no horizontal or vertical flips** (enforced in unit tests).
- **Label Smoothing & Mixup:** Compare plain CNN vs Augmentation + Label Smoothing ($\epsilon = 0.05$) vs Augmentation + Mixup ($\alpha = 0.2$) + Label Smoothing on validation accuracy.
- **Test-Time Augmentation (TTA), Grad-CAM & Efficiency:** Average softmax probabilities over 5 cardinal shifts $\{(0,0), (-1,0), (1,0), (0,-1), (0,1)\}$, visualize Grad-CAM saliency maps on 4 correct and 4 misclassified test digits, compute ECE, and log parameter count, training time, and ms/sample inference latency.

### Task 5 — Frozen-Feature+
- Freeze the validation-winning `MNISTConvNet` backbone (`eval()`, `torch.no_grad()`), extract 128-d features on the identical 60/20/20 splits, standardize on train only, and compare four heads tuned on validation:
  1. **ANN Head** (`TabularMLP(128 -> 128 -> 10)`)
  2. **RBF-SVM Head** (`SVC`)
  3. **Random Forest Head** (`RandomForestClassifier`)
  4. **Bonus Head: Multinomial Logistic Regression** (linear probe testing linear separability of the learned CNN+ embedding space).

### Task 6 — Cross-Task Error Analysis
- Surface lowest-F1 Dry Bean classes, largest Concrete test residuals, Ionosphere small-sample margin errors, and top MNIST confusion pairs (e.g., `4↔9`, `3↔5`, `7↔9`), contrasting what advanced methods improved versus where they had neutral or negative effect.

---

## 3. Empirical Results & Figures (Pending Colab T4 Execution)

Running `Advanced_ML_Plus_Plus.ipynb` in Google Colab (T4 GPU) generates and populates all empirical tables and figures:

- `results/task1_drybean_val_ablation.csv`, `results/task1_drybean_metrics.csv`, `results/task1_drybean_perm_importance.csv`
- `results/task2_concrete_val_ablation.csv`, `results/task2_concrete_metrics.csv`, `results/task2_concrete_residuals_by_bin.csv`
- `results/task3_ionosphere_val_ablation.csv`, `results/task3_ionosphere_metrics.csv`, `results/task3_ionosphere_perm_importance.csv`
- `results/task4_mnist_val_ablation.csv`, `results/task4_mnist_metrics_efficiency.csv`
- `results/task5_frozen_heads_metrics.csv`
- `results/task6_mnist_top_confusions.csv`, `results/summary_metrics.csv`
- `figures/task1_drybean_perm_importance.png`, `figures/task1_drybean_reliability_confusion.png`
- `figures/task2_concrete_residuals.png`
- `figures/task3_ionosphere_diagnostics.png`
- `figures/task4_mnist_gradcam.png`, `figures/task4_mnist_reliability.png`
- `figures/task5_frozen_heads_comparison.png`

---

## 4. Standard (`standard-ml`) vs Advanced (`advanced-ml-plus-plus`) Comparison Table

> **Status:** External reference values are **pending `standard-ml` final metrics**, and advanced values are **pending Google Colab T4 execution**. No numbers are fabricated.

| Task | Primary Metric | `standard-ml` Val (External Ref.) | `standard-ml` Test (External Ref.) | `advanced-ml-plus-plus` Val | `advanced-ml-plus-plus` Test | Key Advanced Addition |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Dry Bean ANN+** | Accuracy / Macro-F1 / ECE | Pending `standard-ml` | Pending `standard-ml` | Pending Colab run | Pending Colab run | Morphological ratios, class-weighted LS, 3-seed ensemble |
| **2. Concrete ANN+** | RMSE (MPa) / $R^2$ / 95% Cov. | Pending `standard-ml` | Pending `standard-ml` | Pending Colab run | Pending Colab run | Domain mix ratios, Huber loss, 3-seed spread intervals |
| **3. Ionosphere SVM+** | Bal. Acc / Acc (Wilson 95% CI) | Pending `standard-ml` | Pending `standard-ml` | Pending Colab run | Pending Colab run | `class_weight='balanced'`, val threshold tuning, Wilson CIs |
| **4. MNIST CNN+** | Accuracy / ECE / Latency | Pending `standard-ml` | Pending `standard-ml` | Pending Colab run | Pending Colab run | Digit-safe aug, Mixup + LS, 5-shift TTA, Grad-CAM |
| **5. Frozen-Feature+** | Best Head Accuracy | Pending `standard-ml` | Pending `standard-ml` | Pending Colab run | Pending Colab run | Frozen CNN+ backbone + ANN/SVM/RF/LogReg heads |

---

## 5. Limitations & Threats to Validity

1. **Single Holdout Split Variance:** Strict avoidance of cross-validation keeps the protocol simple and leak-free, but on small datasets (especially Ionosphere, $n_{\text{test}} = 71$), single-split point estimates have wide confidence intervals.
2. **Ensemble Spread vs Aleatoric Uncertainty:** A 3-seed MLP ensemble captures initialization/optimization variance (epistemic uncertainty) but underestimates irreducible observation noise unless recalibrated on validation residuals.
3. **Subsampled Vision Regime:** Evaluating MNIST on a 10,000-image stratified subsample (6,000 train) amplifies the benefit of digit-safe augmentation and Mixup relative to the full 60,000-image benchmark.

---

## 6. References

1. Koklu, M., & Ozkan, I. A. (2020). *Dry Bean Dataset*. UCI Machine Learning Repository. DOI: `10.24432/C50S4B`.
2. Yeh, I.-C. (1998). *Concrete Compressive Strength*. UCI Machine Learning Repository. DOI: `10.24432/C5PK67`.
3. Sigillito, V., Wing, S., Hutton, L., & Baker, K. (1989). *Ionosphere*. UCI Machine Learning Repository. DOI: `10.24432/C5W01B`.
4. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324.
5. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*.
6. Zhang, H., Cisse, M., Dauphin, Y. N., & Lopez-Paz, D. (2018). mixup: Beyond empirical risk minimization. *ICLR*.
7. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
8. Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *JASA*, 22(158), 209–212.
