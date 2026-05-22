"""
classifier.py
-------------
Unified inference interface supporting two backends:

  RF   - sklearn Pipeline (StandardScaler -> SelectKBest -> RandomForest)
         Input: hand-crafted feature dict  (Objectives 2 & 3)

  CNN  - PQConvNet 1D-CNN via PyTorch
         Input: raw voltage waveform array  (Objective 4)

Both backends return (label, confidence) so the rest of the app is
backend-agnostic.  The CNN backend is used when a 'waveform' key is
present in the features dict OR when backend='cnn' is passed explicitly.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_RF_MODEL_PATH  = _PROJECT_ROOT / "models" / "pq_classifier_rf.pkl"
_CNN_MODEL_PATH = _PROJECT_ROOT / "models" / "pq_cnn_model.pt"

LABELS = [
    "Normal",
    "Voltage Sag",
    "Voltage Swell",
    "Harmonic Distortion",
    "Transient",
    "Voltage Flicker",
]

_rf_model  = None
_cnn_model = None


# ---------------------------------------------------------------------------
# RF backend
# ---------------------------------------------------------------------------

def _load_rf():
    global _rf_model
    if _rf_model is None:
        if not _RF_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"RF model not found: {_RF_MODEL_PATH}\n"
                "Run: python python_modules/generate_dummy_model.py"
            )
        _rf_model = joblib.load(_RF_MODEL_PATH)
    return _rf_model


def _build_feature_vector(features: dict) -> np.ndarray:
    """Build the 13-element feature vector expected by the RF pipeline."""
    fundamental_mag = float(features.get("fundamental_mag", 0.0))
    rms_value       = float(features.get("rms_value", 0.0))
    thd             = float(features.get("thd", 0.0))

    fft_spectrum = features.get("fft_spectrum", np.zeros(10))
    if isinstance(fft_spectrum, (list, tuple)):
        fft_spectrum = np.array(fft_spectrum, dtype=np.float64)
    fft_spectrum = fft_spectrum.flatten()

    n_bins = 10
    if len(fft_spectrum) >= n_bins:
        fft_bins = fft_spectrum[:n_bins]
    else:
        fft_bins = np.pad(fft_spectrum, (0, n_bins - len(fft_spectrum)))

    return np.concatenate([[fundamental_mag, rms_value, thd], fft_bins]).reshape(1, -1)


def _predict_rf(features: dict) -> tuple[str, float, np.ndarray]:
    model    = _load_rf()
    X        = _build_feature_vector(features)
    pred_idx = int(model.predict(X)[0])
    proba    = model.predict_proba(X)[0]
    label    = LABELS[pred_idx] if 0 <= pred_idx < len(LABELS) else str(pred_idx)
    return label, float(proba.max()), proba


# ---------------------------------------------------------------------------
# CNN backend
# ---------------------------------------------------------------------------

def _load_cnn():
    global _cnn_model
    if _cnn_model is None:
        if not _CNN_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"CNN model not found: {_CNN_MODEL_PATH}\n"
                "Run: python python_modules/train_cnn.py"
            )
        import torch
        from python_modules.cnn_model import PQConvNet, WAVEFORM_LEN

        checkpoint  = torch.load(_CNN_MODEL_PATH, map_location="cpu", weights_only=True)
        model       = PQConvNet(n_classes=checkpoint["n_classes"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        _cnn_model = model
    return _cnn_model


def _predict_cnn(waveform: np.ndarray) -> tuple[str, float, np.ndarray]:
    import torch

    model = _load_cnn()

    w = np.asarray(waveform, dtype=np.float32).flatten()

    peak = np.abs(w).max()
    if peak > 1e-9:
        w = w / peak

    from python_modules.cnn_model import WAVEFORM_LEN
    if len(w) >= WAVEFORM_LEN:
        w = w[:WAVEFORM_LEN]
    else:
        w = np.pad(w, (0, WAVEFORM_LEN - len(w)))

    x     = torch.from_numpy(w[None, None, :])
    proba = model.predict_proba(x).squeeze().numpy()   # (n_classes,)

    pred_idx   = int(proba.argmax())
    confidence = float(proba.max())
    label      = LABELS[pred_idx] if 0 <= pred_idx < len(LABELS) else str(pred_idx)
    return label, confidence, proba


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def predict_disturbance(
    features: dict,
    backend: str = "rf",
) -> tuple[str, float, np.ndarray]:
    """Classify a power-quality disturbance.

    Parameters
    ----------
    features : dict
        For RF backend: must contain fundamental_mag, rms_value, thd,
        fft_spectrum.
        For CNN backend: must contain 'waveform' key (raw voltage array).
    backend : str
        'rf'  - RandomForest pipeline  (default)
        'cnn' - 1D-CNN (requires trained pq_cnn_model.pt)

    Returns
    -------
    (label, confidence, all_proba) : (str, float, ndarray shape (n_classes,))
        all_proba contains the probability for every class in LABELS order.
    """
    if backend == "rf" and "waveform" in features:
        backend = "cnn"

    if backend == "cnn":
        waveform = features.get("waveform")
        if waveform is None:
            raise ValueError("CNN backend requires 'waveform' key in features dict.")
        return _predict_cnn(waveform)

    return _predict_rf(features)


def cnn_available() -> bool:
    """Return True if the trained CNN model file exists."""
    return _CNN_MODEL_PATH.exists()


def rf_available() -> bool:
    """Return True if the trained RF model file exists."""
    return _RF_MODEL_PATH.exists()
