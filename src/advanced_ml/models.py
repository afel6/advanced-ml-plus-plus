"""PyTorch neural architectures, Mixup, digit-safe augmentation, TTA, and Grad-CAM."""

from __future__ import annotations

import copy
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms


class TabularMLP(nn.Module):
    """Configurable MLP for tabular classification (Dry Bean) and regression (Concrete)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_dims: Sequence[int] = (128, 64),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.SiLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, out_features))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_tabular_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    hidden_dims: Sequence[int] = (128, 64),
    dropout: float = 0.2,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 128,
    epochs: int = 80,
    patience: int = 15,
    label_smoothing: float = 0.0,
    class_weights: np.ndarray | None = None,
    device: str = "cpu",
) -> tuple[TabularMLP, dict[str, list[float]]]:
    """Train a TabularMLP classifier with Adam + ReduceLROnPlateau and validation checkpointing."""
    model = TabularMLP(
        in_features=X_train.shape[1],
        out_features=num_classes,
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(device)

    weight_tensor = (
        torch.tensor(class_weights, dtype=torch.float32, device=device)
        if class_weights is not None
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=label_smoothing)
    val_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.long, device=device)

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(xb)
        train_loss = running_loss / len(train_ds)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float(val_criterion(val_logits, y_val_t).item())
            val_acc = float((val_logits.argmax(dim=1) == y_val_t).float().mean().item())

        scheduler.step(val_loss)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return model, history


def train_tabular_regressor(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hidden_dims: Sequence[int] = (128, 64),
    dropout: float = 0.1,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
    epochs: int = 250,
    patience: int = 25,
    loss_type: str = "huber",
    huber_delta: float = 5.0,
    device: str = "cpu",
) -> tuple[TabularMLP, dict[str, list[float]]]:
    """Train a TabularMLP regressor (MSE or Huber) with Adam + ReduceLROnPlateau."""
    model = TabularMLP(
        in_features=X_train.shape[1],
        out_features=1,
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(device)

    if loss_type == "huber":
        criterion: nn.Module = nn.HuberLoss(delta=huber_delta)
    elif loss_type == "mse":
        criterion = nn.MSELoss()
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8
    )

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32).unsqueeze(1),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device).unsqueeze(1)

    history: dict[str, list[float]] = {"train_loss": [], "val_rmse": []}
    best_val_rmse = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(xb)
        train_loss = running_loss / len(train_ds)

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_rmse = float(torch.sqrt(F.mse_loss(val_pred, y_val_t)).item())

        scheduler.step(val_rmse)
        history["train_loss"].append(train_loss)
        history["val_rmse"].append(val_rmse)

        if val_rmse < best_val_rmse - 1e-6:
            best_val_rmse = val_rmse
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return model, history


class MNISTConvNet(nn.Module):
    """Compact CNN for MNIST with explicit feature extractor and Grad-CAM target conv layer."""

    def __init__(self, num_classes: int = 10, dropout: float = 0.25) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14x14
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 7x7
        )
        self.last_conv = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(128, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return 128-d pooled convolutional embeddings (for Frozen-feature+ heads)."""
        h = self.block1(x)
        h = self.block2(h)
        h = self.last_conv(h)
        h = self.pool(h).flatten(1)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.classifier(self.dropout(feats))


def build_digit_safe_augmentation() -> transforms.Compose:
    """Digit-safe MNIST augmentation: small rotation, shift, and scale; strictly NO flips."""
    return transforms.Compose(
        [
            transforms.RandomAffine(
                degrees=12.0,
                translate=(0.10, 0.10),
                scale=(0.90, 1.10),
            )
        ]
    )


def mixup_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    num_classes: int = 10,
    alpha: float = 0.2,
    label_smoothing: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Mixup with optional label smoothing, returning (mixed_x, soft_targets)."""
    if rng is None:
        rng = np.random.default_rng()
    batch_size = x.size(0)
    lam = float(rng.beta(alpha, alpha)) if alpha > 0.0 else 1.0
    perm = torch.tensor(rng.permutation(batch_size), dtype=torch.long, device=x.device)

    y_onehot = F.one_hot(y, num_classes=num_classes).float()
    if label_smoothing > 0.0:
        y_onehot = y_onehot * (1.0 - label_smoothing) + label_smoothing / num_classes

    mixed_x = lam * x + (1.0 - lam) * x[perm]
    mixed_y = lam * y_onehot + (1.0 - lam) * y_onehot[perm]
    return mixed_x, mixed_y


def soft_target_cross_entropy(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
    """Cross-entropy loss against continuous soft label distributions."""
    log_probs = F.log_softmax(logits, dim=-1)
    return -(soft_targets * log_probs).sum(dim=-1).mean()


def shift_image_batch(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """Translate a 4D image batch (B, C, H, W) by (dy, dx) pixels with zero-padding."""
    if dy == 0 and dx == 0:
        return x
    b, c, h, w = x.shape
    out = torch.zeros_like(x)
    y_src_start = max(0, -dy)
    y_src_end = min(h, h - dy)
    x_src_start = max(0, -dx)
    x_src_end = min(w, w - dx)

    y_dst_start = max(0, dy)
    y_dst_end = min(h, h + dy)
    x_dst_start = max(0, dx)
    x_dst_end = min(w, w + dx)

    out[:, :, y_dst_start:y_dst_end, x_dst_start:x_dst_end] = x[
        :, :, y_src_start:y_src_end, x_src_start:x_src_end
    ]
    return out


@torch.no_grad()
def tta_predict_proba(
    model: nn.Module,
    x: torch.Tensor,
    shifts: Sequence[tuple[int, int]] = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)),
    batch_size: int = 256,
    device: str = "cpu",
) -> np.ndarray:
    """Test-time augmentation averaging softmax probabilities across small pixel shifts."""
    model.eval()
    probs_accum = []
    n = x.size(0)
    for start in range(0, n, batch_size):
        xb = x[start : start + batch_size].to(device)
        batch_probs = torch.zeros((xb.size(0), model.classifier.out_features), device=device)
        for dy, dx in shifts:
            shifted = shift_image_batch(xb, dy=dy, dx=dx)
            batch_probs += F.softmax(model(shifted), dim=-1)
        batch_probs /= len(shifts)
        probs_accum.append(batch_probs.cpu().numpy())
    return np.concatenate(probs_accum, axis=0)


def compute_gradcam(
    model: MNISTConvNet,
    x_single: torch.Tensor,
    target_class: int | None = None,
) -> np.ndarray:
    """Compute a 28x28 Grad-CAM saliency map in [0, 1] for a single (1, 1, 28, 28) input."""
    model.eval()
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_module: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        activations.append(out.detach())

    def bwd_hook(
        _module: nn.Module,
        _grad_in: tuple[torch.Tensor | None, ...],
        grad_out: tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_out[0] is not None:
            gradients.append(grad_out[0].detach())

    h_fwd = model.last_conv.register_forward_hook(fwd_hook)
    h_bwd = model.last_conv.register_full_backward_hook(bwd_hook)
    try:
        x_in = x_single.clone().detach().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = model(x_in)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())
        score = logits[0, target_class]
        score.backward()

        act = activations[0]  # (1, C, 7, 7)
        grad = gradients[0]  # (1, C, 7, 7)
        weights = grad.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))  # (1, 1, 7, 7)
        cam = F.interpolate(
            cam, size=x_single.shape[-2:], mode="bilinear", align_corners=False
        )
        cam_np = cam.squeeze().cpu().numpy()
        max_val = float(cam_np.max())
        if max_val > 1e-8:
            cam_np = cam_np / max_val
        return np.clip(cam_np, 0.0, 1.0)
    finally:
        h_fwd.remove()
        h_bwd.remove()


def _make_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "relu":
        return nn.ReLU()
    if key == "sigmoid":
        return nn.Sigmoid()
    if key == "tanh":
        return nn.Tanh()
    if key == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation: {name}")


class CoreTabularMLP(nn.Module):
    """Assignment II core MLP supporting ReLU/Sigmoid/Tanh and configurable dropout."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_dims: Sequence[int] = (64, 64),
        activation: str = "relu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(_make_activation(activation))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, out_features))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_trainable_params(model: nn.Module) -> int:
    """Return total number of trainable scalar parameters."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def train_core_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    task: str,
    out_features: int,
    hidden_dims: Sequence[int] = (64, 64),
    activation: str = "relu",
    dropout: float = 0.0,
    lr: float = 1e-3,
    batch_size: int = 64,
    epochs: int = 80,
    patience: int = 15,
    device: str = "cpu",
) -> tuple[CoreTabularMLP, dict[str, list[float]]]:
    """Train CoreTabularMLP with Adam + ReduceLROnPlateau, logging train/val loss, acc, and LR."""
    model = CoreTabularMLP(
        in_features=X_train.shape[1],
        out_features=out_features,
        hidden_dims=hidden_dims,
        activation=activation,
        dropout=dropout,
    ).to(device)

    is_clf = task == "classification"
    criterion: nn.Module = nn.CrossEntropyLoss() if is_clf else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    y_tr_t = (
        torch.tensor(y_train, dtype=torch.long)
        if is_clf
        else torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    )
    y_va_t = (
        torch.tensor(y_val, dtype=torch.long, device=device)
        if is_clf
        else torch.tensor(y_val, dtype=torch.float32, device=device).unsqueeze(1)
    )
    X_va_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32), y_tr_t),
        batch_size=batch_size,
        shuffle=True,
    )

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "lr": [],
    }
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for _ in range(epochs):
        model.train()
        tr_loss_sum, tr_correct, tr_n = 0.0, 0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(xb)
            tr_n += len(xb)
            if is_clf:
                tr_correct += int((out.argmax(dim=1) == yb).sum().item())

        train_loss = tr_loss_sum / tr_n
        train_acc = (tr_correct / tr_n) if is_clf else 0.0

        model.eval()
        with torch.no_grad():
            va_out = model(X_va_t)
            val_loss = float(criterion(va_out, y_va_t).item())
            val_acc = float((va_out.argmax(dim=1) == y_va_t).float().mean().item()) if is_clf else 0.0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        scheduler.step(val_loss)
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return model, history


class CoreScratchCNN(nn.Module):
    """Assignment II scratch CNN: Conv(3x3, same, stride=1)->ReLU->MaxPool(2x2, stride=2) blocks + GAP + ANN(64) + 10."""

    def __init__(self, filters: Sequence[int] = (16, 32), num_classes: int = 10) -> None:
        super().__init__()
        self.filters = tuple(filters)
        self.blocks = nn.ModuleList()
        in_ch = 1
        for out_ch in self.filters:
            self.blocks.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                )
            )
            in_ch = out_ch
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head_fc1 = nn.Linear(in_ch, 64)
        self.head_relu = nn.ReLU(inplace=True)
        self.head_out = nn.Linear(64, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h)
        return self.gap(h).flatten(1)

    def extract_feature_maps(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return post-ReLU conv feature maps from each block for visualization."""
        maps: list[torch.Tensor] = []
        h = x
        for blk in self.blocks:
            h_conv = blk[1](blk[0](h))
            maps.append(h_conv.detach())
            h = blk[2](h_conv)
        return maps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.head_out(self.head_relu(self.head_fc1(feats)))

    def layer_summary(self, input_shape: tuple[int, int, int] = (1, 28, 28)) -> list[dict[str, str | int]]:
        """Compute exact layer-by-layer output shapes and trainable parameter counts."""
        rows: list[dict[str, str | int]] = []
        x = torch.zeros((1, *input_shape))
        rows.append({"layer": "Input", "output_shape": str(tuple(x.shape[1:])), "params": 0})
        h = x
        for idx, blk in enumerate(self.blocks, start=1):
            h = blk[0](h)
            rows.append(
                {
                    "layer": f"Block {idx} Conv2d (3x3, pad=1, s=1)",
                    "output_shape": str(tuple(h.shape[1:])),
                    "params": count_trainable_params(blk[0]),
                }
            )
            h = blk[1](h)
            h = blk[2](h)
            rows.append(
                {
                    "layer": f"Block {idx} ReLU + MaxPool2d (2x2, s=2)",
                    "output_shape": str(tuple(h.shape[1:])),
                    "params": 0,
                }
            )
        h = self.gap(h).flatten(1)
        rows.append({"layer": "GlobalAvgPool2d (Flatten)", "output_shape": str(tuple(h.shape[1:])), "params": 0})
        h = self.head_relu(self.head_fc1(h))
        rows.append(
            {
                "layer": "Dense(64) + ReLU",
                "output_shape": str(tuple(h.shape[1:])),
                "params": count_trainable_params(self.head_fc1),
            }
        )
        h = self.head_out(h)
        rows.append(
            {
                "layer": "Output Dense(10) -> Softmax",
                "output_shape": str(tuple(h.shape[1:])),
                "params": count_trainable_params(self.head_out),
            }
        )
        return rows
