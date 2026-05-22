"""
noise_robustness.py
-------------------
Evaluates both models (RF pipeline and 1D-CNN) across a range of
SNR levels to quantify classification robustness — directly supporting
the "robust" claim in the thesis title.

API
---
evaluate_snr_robustness(snr_levels, n_per_class, seed) -> dict
    Returns per-model accuracy arrays indexed by SNR level.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from python_modules.utils import fallback_feature_extraction
from python_modules.classifier import predict_disturbance, rf_available, cnn_available
from python_modules.cnn_model import CLASSES, WAVEFORM_LEN

FS       = 10_000
DURATION = 0.2

# Default SNR sweep (dB) — 60 dB (clean) down to 10 dB (very noisy)
DEFAULT_SNR_LEVELS = [60, 50, 40, 35, 30, 25, 20, 15, 10]


# ---------------------------------------------------------------------------
# Waveform generator (matches training distribution exactly)
# ---------------------------------------------------------------------------

def _make_waveform(label: str, rng: np.random.Generator) -> np.ndarray:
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

    return y.astype(np.float64)


def _add_noise(y: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise to achieve target SNR (dB)."""
    p_signal = np.mean(y ** 2)
    p_noise  = p_signal / (10 ** (snr_db / 10))
    sigma    = np.sqrt(max(p_noise, 1e-12))
    return y + rng.normal(0, sigma, size=len(y))


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------

def evaluate_snr_robustness(
    snr_levels: list[float] = DEFAULT_SNR_LEVELS,
    n_per_class: int = 50,
    seed: int = 0,
    verbose: bool = False,
) -> dict:
    """
    For each SNR level, generate n_per_class noisy waveforms per class,
    run RF and CNN inference, and record accuracy.

    Returns
    -------
    {
      "snr_levels": [...],
      "rf":  {"accuracies": [...], "per_class": {label: [...]}},
      "cnn": {"accuracies": [...], "per_class": {label: [...]}},
    }
    """
    rng = np.random.default_rng(seed)

    # Pre-generate clean waveforms
    waveforms = {label: [_make_waveform(label, rng) for _ in range(n_per_class)]
                 for label in CLASSES}

    rf_accs   = []
    cnn_accs  = []
    rf_pc     = {label: [] for label in CLASSES}
    cnn_pc    = {label: [] for label in CLASSES}

    rf_ok  = rf_available()
    cnn_ok = cnn_available()

    for snr in snr_levels:
        if verbose:
            print(f"  SNR = {snr:5.1f} dB ...", flush=True)

        rf_correct  = 0
        cnn_correct = 0
        total       = 0

        for label in CLASSES:
            rf_label_correct  = 0
            cnn_label_correct = 0

            for clean in waveforms[label]:
                noisy = _add_noise(clean, snr, rng)

                if rf_ok:
                    feat = fallback_feature_extraction(noisy, fs=FS)
                    pred_rf, _, _p = predict_disturbance(feat, backend="rf")
                    if pred_rf == label:
                        rf_correct += 1
                        rf_label_correct += 1

                if cnn_ok:
                    pred_cnn, _, _p = predict_disturbance(
                        {"waveform": noisy}, backend="cnn"
                    )
                    if pred_cnn == label:
                        cnn_correct += 1
                        cnn_label_correct += 1

                total += 1

            rf_pc[label].append(rf_label_correct / n_per_class if rf_ok else None)
            cnn_pc[label].append(cnn_label_correct / n_per_class if cnn_ok else None)

        n_total = len(CLASSES) * n_per_class
        rf_accs.append(rf_correct / n_total if rf_ok else None)
        cnn_accs.append(cnn_correct / n_total if cnn_ok else None)

    return {
        "snr_levels": snr_levels,
        "n_per_class": n_per_class,
        "rf":  {"accuracies": rf_accs,  "per_class": rf_pc},
        "cnn": {"accuracies": cnn_accs, "per_class": cnn_pc},
    }
