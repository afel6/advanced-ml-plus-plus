"""Tests for calibration (ECE), Wilson CI, threshold tuning, ensemble intervals, CNN+, and Grad-CAM."""

import numpy as np
import pytest
import torch
from torchvision import transforms

from advanced_ml.metrics import (
    ensemble_prediction_intervals,
    expected_calibration_error,
    permutation_importance_fn,
    select_best_threshold,
    split_conformal_intervals,
    wilson_ci,
)
from advanced_ml.models import (
    CoreScratchCNN,
    CoreTabularMLP,
    MNISTConvNet,
    build_digit_safe_augmentation,
    compute_gradcam,
    count_trainable_params,
    mixup_batch,
    tta_predict_proba,
)


def test_ece_perfect_and_bounded():
    y_true = np.array([0, 1, 2, 0, 1, 2])
    perfect_probs = np.eye(3)[y_true]
    cal = expected_calibration_error(y_true, perfect_probs, n_bins=10)
    assert np.isclose(cal.ece, 0.0)
    assert int(cal.bin_counts.sum()) == len(y_true)

    overconf = np.array([[0.95, 0.05], [0.95, 0.05], [0.05, 0.95], [0.05, 0.95]])
    y_bin = np.array([1, 1, 0, 0])  # all wrong at 0.95 confidence
    cal_bad = expected_calibration_error(y_bin, overconf, n_bins=10)
    assert np.isclose(cal_bad.ece, 0.95, atol=1e-6)


def test_wilson_ci_bounds_and_sample_size_width():
    p, lo, hi = wilson_ci(60, 71)
    assert 0.0 <= lo <= p <= hi <= 1.0

    _, lo_small, hi_small = wilson_ci(8, 10)
    _, lo_large, hi_large = wilson_ci(800, 1000)
    assert (hi_small - lo_small) > (hi_large - lo_large)

    p0, lo0, hi0 = wilson_ci(0, 20)
    assert p0 == 0.0 and lo0 == 0.0 and hi0 > 0.0


def test_threshold_selection_recovers_separator():
    scores = np.array([-2.0, -1.5, -0.8, 0.5, 1.2, 2.0])
    y_true = np.array([0, 0, 0, 1, 1, 1])
    thr, curve = select_best_threshold(y_true, scores, metric="youden_j")
    assert -0.8 < thr <= 0.5
    assert float(curve["youden_j"].max()) == 1.0


def test_ensemble_prediction_intervals():
    member_preds = np.array(
        [
            [10.0, 20.0, 30.0],
            [12.0, 22.0, 32.0],
            [11.0, 21.0, 31.0],
        ]
    )
    y_true = np.array([11.0, 21.5, 50.0])  # 2 of 3 covered
    res = ensemble_prediction_intervals(member_preds, y_true=y_true, z_multiplier=1.96)
    assert np.allclose(res["mean"], [11.0, 21.0, 31.0])
    assert np.isclose(res["coverage"], 2.0 / 3.0)
    assert res["mean_width"] > 0.0


def test_split_conformal_intervals_finite_sample_quantile():
    rng = np.random.default_rng(123)
    y_val = rng.normal(0.0, 2.0, size=206)
    val_pred = np.zeros_like(y_val)
    y_test = rng.normal(0.0, 2.0, size=206)
    test_pred = np.zeros_like(y_test)

    res = split_conformal_intervals(y_val, val_pred, test_pred, y_test=y_test, alpha=0.05)
    expected_q = np.ceil((206 + 1) * 0.95) / 206
    assert np.isclose(res["q_level"], expected_q)
    assert res["mean_width"] == pytest.approx(2.0 * res["q_hat"])
    assert 0.85 <= res["coverage"] <= 1.0


def test_permutation_importance_ranks_signal_above_noise():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] > 0).astype(int)

    def score_fn(X_in: np.ndarray, y_in: np.ndarray) -> float:
        return float(np.mean((X_in[:, 0] > 0).astype(int) == y_in))

    imp = permutation_importance_fn(score_fn, X, y, ["signal", "noise1", "noise2"], n_repeats=10)
    assert imp.loc[0, "feature"] == "signal"
    assert imp.loc[0, "importance_mean"] > 0.3
    assert abs(imp.loc[1, "importance_mean"]) < 1e-6


def test_digit_safe_augmentation_has_no_flips():
    aug = build_digit_safe_augmentation()
    for t in aug.transforms:
        assert not isinstance(t, (transforms.RandomHorizontalFlip, transforms.RandomVerticalFlip))


def test_mnist_cnn_mixup_tta_and_gradcam():
    torch.manual_seed(0)
    model = MNISTConvNet(num_classes=10)
    x = torch.randn(4, 1, 28, 28)
    y = torch.tensor([0, 1, 2, 3])

    feats = model.extract_features(x)
    assert feats.shape == (4, 128)

    xm, ym = mixup_batch(x, y, num_classes=10, alpha=0.2, label_smoothing=0.05)
    assert xm.shape == x.shape
    assert ym.shape == (4, 10)
    assert torch.allclose(ym.sum(dim=1), torch.ones(4), atol=1e-5)

    probs = tta_predict_proba(model, x, device="cpu")
    assert probs.shape == (4, 10)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    cam = compute_gradcam(model, x[:1], target_class=2)
    assert cam.shape == (28, 28)
    assert float(cam.min()) >= 0.0 and float(cam.max()) <= 1.0


def test_core_ann_activations_and_core_cnn_1_3_shapes_and_params():
    for act in ("relu", "sigmoid", "tanh"):
        mlp = CoreTabularMLP(16, 7, hidden_dims=(64, 64), activation=act, dropout=0.3)
        out = mlp(torch.randn(4, 16))
        assert out.shape == (4, 7)
        assert count_trainable_params(mlp) == 5703

    expected_params = {(16, 32): 7562, (16, 32, 64): 28106, (32, 64): 23626}
    x = torch.randn(2, 1, 28, 28)
    for flt, exp_p in expected_params.items():
        cnn = CoreScratchCNN(filters=flt)
        assert count_trainable_params(cnn) == exp_p
        assert cnn(x).shape == (2, 10)
        assert cnn.extract_features(x).shape == (2, flt[-1])
        fmaps = cnn.extract_feature_maps(x)
        assert len(fmaps) == len(flt)
        assert len(cnn.layer_summary()) >= 2 * len(flt) + 3
