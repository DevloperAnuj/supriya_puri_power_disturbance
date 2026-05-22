"""
train_cnn.py
------------
Trains the PQConvNet (1D-CNN) on synthetic raw voltage waveforms and
saves the model to models/pq_cnn_model.pt.

Research Objective 4 - deep learning approach.

Run:
    python python_modules/train_cnn.py

Compares CNN vs RF pipeline accuracy so results can be included in
the thesis comparison table (Objective 5).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from python_modules.cnn_model import PQConvNet, CLASSES, WAVEFORM_LEN

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
N_SAMPLES_PER_CLASS = 800
FS                  = 10_000
DURATION            = 0.2
EPOCHS              = 40
BATCH_SIZE          = 64
LR                  = 1e-3
DEVICE              = torch.device("cpu")


# ---------------------------------------------------------------------------
# Synthetic waveform generation  (raw samples, not extracted features)
# ---------------------------------------------------------------------------

def _simulate_waveform(label: str, rng: np.random.Generator) -> np.ndarray:
    """Generate a 2000-sample voltage waveform for the given disturbance class."""
    n         = WAVEFORM_LEN
    t         = np.linspace(0, DURATION, n, endpoint=False)
    amplitude = rng.uniform(0.95, 1.05)

    y = amplitude * np.sin(2 * np.pi * 50 * t)

    if label == "Voltage Sag":
        depth = rng.uniform(0.10, 0.80)
        t_on  = rng.uniform(0.03, 0.07)
        t_off = rng.uniform(0.13, 0.18)
        y[(t >= t_on) & (t <= t_off)] *= (1.0 - depth)

    elif label == "Voltage Swell":
        factor = rng.uniform(1.10, 2.00)
        t_on   = rng.uniform(0.03, 0.07)
        t_off  = rng.uniform(0.13, 0.18)
        y[(t >= t_on) & (t <= t_off)] *= factor

    elif label == "Harmonic Distortion":
        thd_frac = rng.uniform(0.08, 0.50)
        for order, weight in zip([3, 5, 7], [0.6, 0.3, 0.1]):
            y += amplitude * thd_frac * weight * np.sin(2 * np.pi * 50 * order * t)

    elif label == "Transient":
        trans_time = rng.uniform(0.04, 0.16)
        trans_mag  = rng.uniform(2.0, 5.0) * amplitude
        trans_dur  = rng.uniform(0.0005, 0.003)
        mask = (t >= trans_time) & (t <= trans_time + trans_dur)
        tau  = trans_dur / 3
        y[mask] += trans_mag * np.exp(-(t[mask] - trans_time) / tau)

    elif label == "Voltage Flicker":
        flicker_freq  = rng.uniform(1.0, 25.0)
        flicker_depth = rng.uniform(0.05, 0.15)
        modulation    = 1.0 + flicker_depth * np.sin(2 * np.pi * flicker_freq * t)
        y = amplitude * modulation * np.sin(2 * np.pi * 50 * t)

    y += rng.normal(0, 0.01, size=n)
    return y.astype(np.float32)


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------

def build_dataset(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    X_list, y_list = [], []
    for class_idx, label in enumerate(CLASSES):
        print(f"  Generating {N_SAMPLES_PER_CLASS} waveforms for '{label}' ...")
        for _ in range(N_SAMPLES_PER_CLASS):
            X_list.append(_simulate_waveform(label, rng))
            y_list.append(class_idx)
    X = np.array(X_list, dtype=np.float32)   # (N, 2000)
    y = np.array(y_list, dtype=np.int64)
    return X, y


def normalise(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample peak normalisation -> each waveform scaled to [-1, 1]."""
    peak = np.abs(X_train).max(axis=1, keepdims=True).clip(min=1e-9)
    X_train = X_train / peak
    peak_test = np.abs(X_test).max(axis=1, keepdims=True).clip(min=1e-9)
    X_test = X_test / peak_test
    return X_train, X_test


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_epoch(model: nn.Module, loader: DataLoader, opt: torch.optim.Optimizer,
                criterion: nn.Module) -> float:
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        opt.zero_grad()
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        loss.backward()
        opt.step()
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    correct = 0
    for X_batch, y_batch in loader:
        preds    = model(X_batch).argmax(dim=1)
        correct += (preds == y_batch).sum().item()
    return correct / len(loader.dataset)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    sep = "=" * 65
    rng = np.random.default_rng(seed=42)

    print(sep)
    print("  POWER QUALITY CNN  -  TRAINING  (Objective 4)")
    print(sep)
    print(f"  Model     : PQConvNet  (1D-CNN, raw waveform input)")
    print(f"  Input     : {WAVEFORM_LEN} samples  ({FS} Hz x {DURATION} s)")
    print(f"  Classes   : {CLASSES}")
    print(f"  Device    : {DEVICE}")
    print()

    # ── 1. generate dataset ───────────────────────────────────────────────
    X, y = build_dataset(rng)
    print(f"\n  Dataset  : {X.shape[0]} waveforms  x  {X.shape[1]} samples")

    # ── 2. split ──────────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_test = normalise(X_train, X_test)

    # Add channel dim: (N, 1, L)
    X_train_t = torch.from_numpy(X_train[:, None, :])
    X_test_t  = torch.from_numpy(X_test[:,  None, :])
    y_train_t = torch.from_numpy(y_train)
    y_test_t  = torch.from_numpy(y_test)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t),
                              batch_size=BATCH_SIZE, shuffle=True)
    test_loader  = DataLoader(TensorDataset(X_test_t,  y_test_t),
                              batch_size=BATCH_SIZE)

    # ── 3. model / optimiser / loss ───────────────────────────────────────
    model     = PQConvNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Trainable parameters: {n_params:,}")
    print(f"  Training {EPOCHS} epochs  (batch={BATCH_SIZE}, lr={LR})\n")
    print(f"  {'Epoch':>6}  {'Train loss':>12}  {'Train acc':>10}  {'Val acc':>10}")
    print(f"  {'-'*6}  {'-'*12}  {'-'*10}  {'-'*10}")

    best_val_acc = 0.0
    best_state   = None

    for epoch in range(1, EPOCHS + 1):
        loss     = train_epoch(model, train_loader, optimizer, criterion)
        train_acc = evaluate(model, train_loader)
        val_acc   = evaluate(model, test_loader)
        scheduler.step()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1:
            print(f"  {epoch:>6}  {loss:>12.4f}  {train_acc:>10.4%}  {val_acc:>10.4%}")

    # ── 4. restore best weights and final evaluation ──────────────────────
    model.load_state_dict(best_state)
    model.eval()

    print(f"\n  Best validation accuracy: {best_val_acc:.4%}")

    # Full classification report
    all_preds, all_true = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            preds = model(X_batch).argmax(dim=1)
            all_preds.extend(preds.numpy())
            all_true.extend(y_batch.numpy())

    print(f"\n  Classification report (CNN, test split):")
    print(classification_report(all_true, all_preds, target_names=CLASSES, digits=4))

    cm = confusion_matrix(all_true, all_preds)
    print("  Confusion matrix (rows=true, cols=predicted):")
    hdr = "  " + "  ".join(f"{l[:8]:>10}" for l in CLASSES)
    print(hdr)
    for i, row in enumerate(cm):
        print(f"  {CLASSES[i][:8]:>10}  " + "  ".join(f"{v:>10}" for v in row))

    # ── 5. save model ─────────────────────────────────────────────────────
    model_dir  = Path(__file__).resolve().parent.parent / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "pq_cnn_model.pt"

    torch.save({
        "model_state_dict":  best_state,
        "n_classes":         len(CLASSES),
        "waveform_len":      WAVEFORM_LEN,
        "classes":           CLASSES,
    }, model_path)

    # meta json alongside RF meta
    meta_path = model_dir / "pq_cnn_model.meta.json"
    meta = {
        "architecture":   "PQConvNet-1D-CNN",
        "input_shape":    [1, WAVEFORM_LEN],
        "n_classes":      len(CLASSES),
        "classes":        CLASSES,
        "epochs":         EPOCHS,
        "batch_size":     BATCH_SIZE,
        "lr":             LR,
        "n_params":       n_params,
        "best_val_acc":   float(best_val_acc),
        "normalisation":  "per-sample peak normalisation to [-1, 1]",
    }
    meta_path.write_text(json.dumps(meta, indent=2))

    print(f"\n  Model saved -> {model_path}")
    print(f"  Meta  saved -> {meta_path}")
    print(sep)


if __name__ == "__main__":
    main()
