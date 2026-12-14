# ADVANCED-ML-PLUS-PLUS — Technical Report

**Author:** Raouf (individual work, COE305 advanced portfolio deliverable)  
**Execution Environment:** Google Colab Tesla T4 GPU (`PyTorch 2.14.1+cu130`, `Python 3.13.18`)  
**Total End-to-End Runtime:** `374.7 s` (`6.24 min`)

---

## 1. Pre-Specified Experimental Protocol

To ensure a fair, leak-free evaluation comparable to standard course baselines, all methodological decisions were locked prior to inspecting any test metrics:

1. **Zero Cross-Validation:** Cross-validation is not used anywhere (neither for hyperparameter search, nor for probability calibration, nor for decision-threshold selection). Every model, loss, hyperparameter, and threshold choice is made strictly on the **validation** split.
2. **Fit-on-Train-Only Preprocessing:** All imputers, scalers, inverse-frequency class weights, and image normalization statistics are fitted exclusively on the **training** split and applied unchanged to validation and test. Row-wise domain feature engineering introduces zero cross-sample statistics.
3. **Single Test Evaluation:** Each task's held-out **test** split is evaluated once at the end after validation selection is frozen.
4. **Optimization:** Neural networks use `Adam` + `ReduceLROnPlateau` monitoring validation loss/RMSE.
5. **Honest Negative-Result Policy:** Neutral and negative effects (e.g., label smoothing degrading calibration on well-separated Dry Bean clusters, raw 3-seed ensemble spread under-covering Concrete targets, Mixup and 5-shift TTA failing to improve MNIST test accuracy) are reported verbatim without cherry-picking.

### Datasets & Identical 60/20/20 Splits (`seed = 42`)

| Task | Dataset | Source / DOI | Samples × Raw Features | Split Strategy (Train / Val / Test) |
| :--- | :--- | :--- | :--- | :--- |
| **1. Dry Bean ANN+** | Dry Bean | UCI 602 (`10.24432/C50S4B`) | 13,611 × 16 (→ 22 eng.), 7 classes | Stratified 60/20/20 (8,166 / 2,722 / 2,723) |
| **2. Concrete ANN+** | Concrete Strength | UCI 165 (`10.24432/C5PK67`) | 1,030 × 8 (→ 16 eng.), MPa | Quintile-stratified 60/20/20 (618 / 206 / 206) |
| **3. Ionosphere SVM+** | Ionosphere | UCI 52 (`10.24432/C5W01B`) | 351 × 34, binary (`g`/`b`) | Stratified 60/20/20 (210 / 70 / 71) |
| **4. MNIST CNN+** | MNIST (10k pool) | `torchvision.datasets.MNIST` | 10,000 × 28×28, 10 classes | Stratified 60/20/20 (6,000 / 2,000 / 2,000) |
| **5. Frozen-Feature+** | MNIST (10k pool) | Frozen Task 4 CNN+ backbone | 128-d embeddings | Identical 6,000 / 2,000 / 2,000 |

---

## 2. Task-by-Task Results & Interpretation

### Task 1 — Dry Bean ANN+ (Morphological Ratios, Label Smoothing, Class Weighting, 3-Seed Ensemble)

Six row-wise morphological ratios (`Area_to_Perimeter2`, `Convexity_Deficit`, `Major_to_Minor_Axis`, `EquivDiam_to_MajorAxis`, `Perimeter_to_EquivDiam`, `Log1p_Area`) were appended before train-only standardization. Five candidate configurations were compared strictly on validation Macro-F1:

| Configuration | Val Accuracy | Val Macro-F1 | Val ECE |
| :--- | :---: | :---: | :---: |
| `ANN+_128_64_CE` *(selected)* | **0.9383** | **0.9472** | 0.0134 |
| `ANN+_256_128_64_ClassW_LS` | 0.9368 | 0.9458 | 0.0718 |
| `ANN+_128_64_ClassW` | 0.9361 | 0.9452 | **0.0110** |
| `ANN+_128_64_LS0.05` | 0.9357 | 0.9451 | 0.0538 |
| `ANN+_128_64_ClassW_LS` | 0.9313 | 0.9422 | 0.0824 |

**3-Seed Ensemble (`seeds = [42, 102, 202]`, `ANN+_128_64_CE`, runtime `112.6 s`):**
- **Validation:** Accuracy `0.9379`, Macro-F1 `0.9464`, ECE `0.0118` (ensembling improved validation ECE from `0.0134` to `0.0118`).
- **Test (single evaluation):** Accuracy **`0.9251`**, Macro-F1 **`0.9363`**, Weighted-F1 **`0.9252`**, ECE **`0.0138`**.

![Dry Bean ANN+ Validation Permutation Importance](figures/task1_drybean_perm_importance.png)

![Dry Bean ANN+ Test Reliability Diagram and Confusion Matrix](figures/task1_drybean_reliability_confusion.png)

**Interpretation:** Two engineered features — `Log1p_Area` (rank #5, ΔMacro-F1 = `0.0760 ± 0.0046`) and `Major_to_Minor_Axis` (rank #8, ΔMacro-F1 = `0.0546 ± 0.0034`) — contributed strongly alongside `ShapeFactor1` (`0.1209`), `ConvexArea` (`0.0963`), and `ShapeFactor4` (`0.0827`). Honestly reporting negative ablation results: label smoothing (`0.05`) hurt both Macro-F1 and calibration (raising ECE from `0.0134` to `0.0538–0.0824`) because Dry Bean classes are tightly clustered and soft targets induce systematic under-confidence. Hardest test classes were `SIRA` (F1 `0.8705`), `DERMASON` (`0.9203`), and `BARBUNYA` (`0.9228`), reflecting physical size/shape overlap between Sira and Dermason beans.

---

### Task 2 — Concrete ANN+ (Civil-Engineering Domain Features, Huber Loss, 3-Seed Uncertainty Intervals)

Eight civil-engineering domain features (`Total_Binder`, `Water_Cement_Ratio`, `Water_Binder_Ratio`, `Total_Aggregate`, `Fine_to_Coarse_Agg_Ratio`, `Aggregate_to_Binder_Ratio`, `Superplasticizer_to_Binder_Ratio`, `Log1p_Age`) were engineered row-wise. Huber loss consistently outperformed MSE on validation RMSE:

| Configuration | Val RMSE (MPa) | Val MAE (MPa) | Val R² |
| :--- | :---: | :---: | :---: |
| `ANN+_128_128_64_Huber5` *(selected)* | **4.997** | **3.702** | **0.9064** |
| `ANN+_128_64_Huber8` | 5.241 | 3.794 | 0.8971 |
| `ANN+_128_64_Huber5` | 5.244 | 3.848 | 0.8970 |
| `ANN+_128_64_MSE` | 5.346 | 3.920 | 0.8929 |

**3-Seed Ensemble (`ANN+_128_128_64_Huber5`, runtime `44.0 s`):**
- **Validation:** RMSE `4.964 MPa`, MAE `3.535 MPa`, R² `0.9077` (ensembling beat the single seed's `4.997 MPa`).
- **Test (single evaluation):** RMSE **`4.175 MPa`**, MAE **`3.235 MPa`**, R² **`0.9360`**.
- **Prediction Intervals on Test:**
  - Raw epistemic spread (`mean ± 1.96 * std`): empirical coverage **`33.0%`**, mean width `3.48 MPa`.
  - Validation-calibrated spread (`k_val_95 = 23.74` fitted strictly on validation residuals): empirical coverage **`96.6%`**, mean width `42.14 MPa`.

| Diagnostic Slice | Count | Mean Abs Error (MPa) | Std Abs Error (MPa) |
| :--- | :---: | :---: | :---: |
| Age `1–7d` | 56 | 2.43 | 2.05 |
| Age `8–28d` | 96 | 3.77 | 3.01 |
| Age `29–90d` | 26 | 3.13 | 2.42 |
| Age `91–365d` | 28 | 3.11 | 2.21 |
| Strength `<20 MPa` | 39 | 2.74 | 2.56 |
| Strength `20–40 MPa` | 94 | 2.68 | 2.17 |
| Strength `40–60 MPa` | 55 | 4.02 | 3.06 |
| Strength `>60 MPa` | 18 | 4.83 | 2.70 |

![Concrete ANN+ Test Residuals by Curing Age and Strength Band](figures/task2_concrete_residuals.png)

**Interpretation:** Combining water/binder domain ratios, `log1p(Age)`, Huber loss (`δ = 5.0 MPa`), and 3-seed ensembling delivered strong generalization (`Test R² = 0.9360`, `RMSE = 4.175 MPa`). Crucially, raw 3-seed spread severely under-covered (`33.0%` vs nominal 95%) because member disagreement captures only epistemic variance, not aleatoric measurement noise in concrete mixes; recalibrating the spread scale strictly on validation restored `96.6%` test coverage. Residual diagnostics reveal clear heteroscedasticity: absolute errors nearly double above `40 MPa` (`4.02–4.83 MPa`) compared to `<40 MPa` (`2.68–2.74 MPa`), and the five largest test residuals (`10.6–13.2 MPa`) all occurred in 14–28 day mixes.

---

### Task 3 — Ionosphere SVM+ (`class_weight='balanced'`, Validation Threshold Tuning, Wilson CIs)

Thirty-two RBF/Linear SVM configurations were evaluated on validation balanced accuracy (no CV, no CV-based calibration):
- **Validation Winner:** `rbf_C0.5_gscale_cwbalanced` achieved **Val BalAcc `0.9489`** (Val Acc `0.9571`, Val F1 `0.9670`), edging out unweighted `rbf_C0.5_gscale_cwNone` (Val BalAcc `0.9400`, Val Acc `0.9571`) and far exceeding all Linear kernels (best Linear Val BalAcc `0.7978`).
- **Validation Threshold Tuning:** Maximizing Youden's $J$ on validation `decision_function` scores selected `t* = -0.000`, matching the default `0.0` boundary — confirming `class_weight='balanced'` already balanced sensitivity and specificity on validation.
- **Test (single evaluation, $n_{\text{test}} = 71$, runtime `0.59 s`):**

| Threshold Setting | Test Acc (Wilson 95% CI) | Test Sensitivity (Wilson 95% CI) | Test Specificity (Wilson 95% CI) | Test BalAcc | Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Default (`t = 0.0`) | **0.9859** `[0.924, 0.998]` | **1.000** `[0.923, 1.000]` | **0.960** `[0.805, 0.993]` | **0.9800** | **0.9892** |
| Val-Tuned (`t = -0.000`) | **0.9859** `[0.924, 0.998]` | **1.000** `[0.923, 1.000]` | **0.960** `[0.805, 0.993]` | **0.9800** | **0.9892** |

![Ionosphere SVM+ Validation Threshold Trade-off and Permutation Importance](figures/task3_ionosphere_diagnostics.png)

**Small-Sample Interpretation:** Although the RBF-SVM misclassified only 1 of 71 test returns (`98.59%`), the exact Wilson 95% CI for negative-class specificity spans `18.8` percentage points (`[0.805, 0.993]`) because only 25 `"b"` samples exist in the test split. Validation permutation importance shows signal distributed across multiple radar pulse-pair attributes (`Attribute8`: `0.0221`, `Attribute19`: `0.0214`, `Attribute16`: `0.0211`, `Attribute29`: `0.0206`, `Attribute34`: `0.0206`), with `Attribute2` (constant zero feature) at `0.0000`.

---

### Task 4 — MNIST CNN+ (Digit-Safe Augmentation, Label Smoothing, Mixup, TTA, Grad-CAM, Efficiency)

Three `MNISTConvNet` (`140,778` parameters) variants were trained for 25 epochs on the 6,000-image stratified training split (normalized with train-only `mean = 0.1310`, `std = 0.3085`):

| Variant | Val Accuracy | Val ECE | Train Time (T4) |
| :--- | :---: | :---: | :---: |
| `CNN+_Aug_LS0.05` *(selected)* | **0.9930** | 0.0465 | 77.3 s |
| `CNN+_Aug_Mixup0.2_LS0.05` | 0.9900 | 0.0938 | 76.8 s |
| `CNN_Plain` | 0.9890 | **0.0048** | 13.9 s |

**Test Evaluation & Efficiency (`CNN+_Aug_LS0.05`, `140,778` params):**

| Inference Mode | Test Acc | Test Macro-F1 | Test ECE | Train Time | Inference Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Single-Pass | **0.9905** | **0.9905** | **0.0425** | 77.3 s | **0.028 ms/sample** |
| 5-Shift TTA | 0.9900 | 0.9900 | 0.0433 | 77.3 s | 0.138 ms/sample (5.0×) |

![MNIST CNN+ Grad-CAM Saliency for Correct and Misclassified Examples](figures/task4_mnist_gradcam.png)

![MNIST CNN+ Test Reliability Diagram](figures/task4_mnist_reliability.png)

**Interpretation (Honest Positive & Negative Results):** Digit-safe affine augmentation + label smoothing cut validation error by 36% relative to the plain CNN (`0.9890` → `0.9930`). However, two advanced additions did **not** help: (1) adding Mixup (`α = 0.2`) reduced validation accuracy to `0.9900` and doubled validation ECE (`0.0938`), likely because 25 epochs is too short for Mixup's stronger regularization to converge; (2) 5-shift TTA added 1 extra error on test (`0.9900` vs `0.9905`) while increasing inference latency 5× (`0.028` → `0.138 ms/sample`). Label smoothing also introduced mild under-confidence (`Test ECE = 0.0425`), since soft targets cap predicted probabilities near `0.95` while true accuracy exceeds `99%`. Grad-CAM confirms attention focuses on discriminative digit strokes on correct examples and on ambiguous loops/stems on errors (top confusion pairs: `4→9` [3], `0→8` [2]).

---

### Task 5 — Frozen-Feature+ (128-d Frozen CNN+ Backbone + Four Classification Heads)

Freezing `CNN+_Aug_LS0.05` (`eval()`, `torch.no_grad()`) and scaling 128-d embeddings strictly on TRAIN yielded:

| Classification Head | Val Accuracy | Test Accuracy | Test Macro-F1 | Train Time |
| :--- | :---: | :---: | :---: | :---: |
| `RBF-SVM Head (C=1.0)` *(best val)* | **0.9945** | 0.9890 | 0.9890 | 1.25 s |
| `ANN Head (MLP 128)` | 0.9940 | **0.9900** | 0.9900 | 4.42 s |
| `Bonus: Logistic Regression (C=0.1)` | 0.9935 | **0.9900** | **0.9900** | **0.68 s** |
| `Random Forest Head (depth=15)` | 0.9910 | 0.9885 | 0.9885 | 14.70 s |

![Frozen-Feature+ Head Comparison on 128-d CNN+ Embeddings](figures/task5_frozen_heads_comparison.png)

**Interpretation:** The bonus **Logistic Regression** linear probe trained in just `0.68 s` and matched the ANN head at `0.9900` test accuracy (within 0.05% of the end-to-end CNN+), proving that the augmented CNN+ backbone learns an almost linearly separable 128-d feature space. Random Forest trailed slightly (`0.9885`) and was 21× slower (`14.70 s`) due to axis-aligned tree splits on rotated dense embeddings.

---

## 3. Cross-Task Error Analysis: What Advanced Methods Fixed vs. What They Did Not

| Task | What Advanced Methods Fixed | What Did NOT Improve (Honest Accounting) | Hardest Remaining Errors |
| :--- | :--- | :--- | :--- |
| **Dry Bean ANN+** | Morphological ratios (`Log1p_Area`, `Major_to_Minor_Axis`) ranked in top-8 importance; 3-seed ensemble improved validation calibration (`ECE 0.0134 → 0.0118`). | Label smoothing (`0.05`) and class weighting lowered validation Macro-F1 and worsened ECE (`0.0538–0.0824`). | `SIRA` (F1 `0.8705`) confused with `DERMASON` (`0.9203`). |
| **Concrete ANN+** | Domain ratios + `log1p(Age)` + Huber loss (`δ = 5`) reduced Val RMSE from `5.346` (MSE) to `4.964` (3-seed ensemble), reaching `4.175 MPa` (`R² = 0.9360`) on test; val-calibrated spread reached `96.6%` coverage. | Raw 3-seed spread (`±1.96 std`) severely under-covered test targets (`33.0%`). | High-strength mixes (`>60 MPa`, MAE `4.83 MPa`) and 14–28d outliers (`10.6–13.2 MPa`). |
| **Ionosphere SVM+** | `class_weight='balanced'` improved Val BalAcc (`0.9400 → 0.9489`) and achieved `98.59%` test accuracy (`100%` sensitivity, `96%` specificity). | Validation threshold sweep yielded `t* = 0.0`, adding no gain beyond `class_weight='balanced'`. | Single negative return misclassified; wide Wilson CI (`[0.805, 0.993]`) from $n_{\text{neg}} = 25$. |
| **MNIST CNN+ & Frozen+** | Digit-safe augmentation + LS cut validation error by 36% (`0.9890 → 0.9930`) and produced 128-d embeddings where a `0.68 s` Logistic Regression probe achieved `99.00%` test accuracy. | Mixup (`α = 0.2`) hurt Val Acc (`0.9900`) and ECE (`0.0938`); 5-shift TTA slightly reduced test Acc (`0.9900` vs `0.9905`) at 5× latency; LS increased ECE (`0.0425` vs plain `0.0048`). | Ambiguous handwritten `4→9` (3) and `0→8` (2). |

---

## 4. Standard (`standard-ml`) vs. Advanced (`advanced-ml-plus-plus`) Comparison Table

> **External Reference Status:** `standard-ml` headline validation/test metrics are **pending `standard-ml` final metrics** (kept strictly separated; no files or unverified numbers imported).

| Task | Primary Metric | `standard-ml` Val (External Ref.) | `standard-ml` Test (External Ref.) | `advanced-ml-plus-plus` Val | `advanced-ml-plus-plus` Test |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. Dry Bean ANN+** | Acc / Macro-F1 / ECE | Pending `standard-ml` | Pending `standard-ml` | `0.9379` / `0.9464` / `0.0118` | `0.9251` / `0.9363` / `0.0138` |
| **2. Concrete ANN+** | RMSE (MPa) / R² / Cov. | Pending `standard-ml` | Pending `standard-ml` | `4.964` / `0.9077` / — | `4.175` / `0.9360` / `96.6%` (val-cal) |
| **3. Ionosphere SVM+** | BalAcc / Acc (95% CI) | Pending `standard-ml` | Pending `standard-ml` | `0.9489` / `0.9571` | `0.9800` / `0.9859` `[0.924, 0.998]` |
| **4. MNIST CNN+** | Acc (Std / TTA) / ECE | Pending `standard-ml` | Pending `standard-ml` | `0.9930` / `0.0465` | `0.9905` / `0.9900` / `0.0425` |
| **5. Frozen-Feature+** | Best Head Acc | Pending `standard-ml` | Pending `standard-ml` | `0.9945` (RBF-SVM) | `0.9900` (ANN & LogReg) |

---

## 5. Limitations & Threats to Validity

1. **Single Holdout Split Variance:** Enforcing zero cross-validation prevents CV leakage and preserves strict comparability, but increases estimate variance on small datasets (especially Ionosphere, $n_{\text{test}} = 71$, where 1 error = `1.41%` accuracy and `4.0%` specificity).
2. **Epistemic vs. Aleatoric Uncertainty:** Three-seed MLP ensembles underestimate total predictive uncertainty unless recalibrated on held-out validation residuals, which in turn widens intervals (`42.1 MPa`) when validation residuals contain heavy tails.
3. **Training Budget Under Heavy Regularization:** Mixup (`α = 0.2`) typically requires longer schedules (>50 epochs) to outperform label smoothing alone; on our 25-epoch T4 budget, it under-converged.

---

## 6. Topic-Research References

1. **ANNs & Optimization:** Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533–536. Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*. Ioffe, S., & Szegedy, C. (2015). Batch Normalization: Accelerating deep network training by reducing internal covariate shift. *ICML*.
2. **SVM Kernels:** Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297. Schölkopf, B., & Smola, A. J. (2002). *Learning with Kernels*. MIT Press.
3. **Convolutional Neural Networks:** LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
4. **Augmentation, Label Smoothing & Mixup:** Shorten, C., & Khoshgoftaar, T. M. (2019). A survey on image data augmentation for deep learning. *Journal of Big Data*, 6(1), 60. Szegedy, C., et al. (2016). Rethinking the Inception architecture for computer vision. *CVPR*. Zhang, H., Cisse, M., Dauphin, Y. N., & Lopez-Paz, D. (2018). mixup: Beyond empirical risk minimization. *ICLR*.
5. **Visual Saliency (Grad-CAM):** Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
6. **Calibration, Deep Ensembles & Robust Loss:** Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*. Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *NeurIPS*. Huber, P. J. (1964). Robust estimation of a location parameter. *Annals of Mathematical Statistics*, 35(1), 73–101.
7. **Small-Sample Inference & Permutation Importance:** Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *JASA*, 22(158), 209–212. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
8. **Datasets:**
   - Dry Bean: Koklu, M., & Ozkan, I. A. (2020). *Computers and Electronics in Agriculture*, 174, 105507. UCI ID 602, DOI `10.24432/C50S4B`.
   - Concrete Compressive Strength: Yeh, I.-C. (1998). *Cement and Concrete Research*, 28(12), 1797–1808. UCI ID 165, DOI `10.24432/C5PK67`.
   - Ionosphere: Sigillito, V. G., et al. (1989). *Johns Hopkins APL Technical Digest*, 10(3), 262–266. UCI ID 52, DOI `10.24432/C5W01B`.
   - MNIST: LeCun, Y., Cortes, C., & Burges, C. J. (1998). *The MNIST Database of Handwritten Digits*.
