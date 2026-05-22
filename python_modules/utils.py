"""
utils.py
--------
Shared helpers for:
  - Converting MATLAB data types to Python / NumPy equivalents.
  - SciPy-based fallback feature extraction (used when MATLAB Engine is
    unavailable or raises an error).
"""

from __future__ import annotations

import numpy as np
from scipy import signal as scipy_signal


# ---------------------------------------------------------------------------
# MATLAB ↔ Python conversion
# ---------------------------------------------------------------------------

def matlab_array_to_numpy(matlab_array) -> np.ndarray:
    """Convert a MATLAB numeric array (matlab.double / matlab.single) to a
    flat 1-D NumPy float64 array.

    Works whether the engine returns a 1×N row vector or an N×1 column vector.
    """
    try:
        # matlab.engine returns objects with a _data attribute or support list()
        arr = np.array(matlab_array).flatten()
    except Exception:
        arr = np.array(list(matlab_array)).flatten()
    return arr.astype(np.float64)


def matlab_struct_to_dict(matlab_struct) -> dict:
    """Recursively convert a MATLAB struct (returned by matlab.engine) to a
    plain Python dict.

    Numeric scalars become Python floats; numeric arrays become NumPy arrays;
    nested structs recurse.
    """
    result: dict = {}
    try:
        field_names = matlab_struct._fieldnames
    except AttributeError:
        # Older engine versions expose fieldnames differently
        field_names = list(matlab_struct.keys())

    for field in field_names:
        value = getattr(matlab_struct, field, None)
        if value is None:
            try:
                value = matlab_struct[field]
            except Exception:
                value = None

        if hasattr(value, '_fieldnames') or hasattr(value, 'keys'):
            result[field] = matlab_struct_to_dict(value)
        else:
            try:
                arr = np.array(value).flatten()
                result[field] = float(arr[0]) if arr.size == 1 else arr.astype(np.float64)
            except Exception:
                result[field] = value
    return result


# ---------------------------------------------------------------------------
# SciPy fallback feature extraction
# ---------------------------------------------------------------------------

def fallback_feature_extraction(
    y: np.ndarray,
    fs: int = 10_000,
) -> dict:
    """Pure-Python / SciPy feature extractor used when MATLAB is unavailable.

    Returns a dict with the same keys as the MATLAB extract_features struct:
      fundamental_mag, rms_value, thd, fft_spectrum
    """
    n = len(y)

    # --- FFT ---
    Y  = np.fft.rfft(y)
    P1 = np.abs(Y) / n
    P1[1:-1] *= 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    # --- Fundamental (50 Hz) ---
    idx50 = int(np.argmin(np.abs(freqs - 50)))
    fundamental_mag = float(P1[idx50])

    # --- RMS ---
    rms_value = float(np.sqrt(np.mean(y ** 2)))

    # --- THD (manual) ---
    harm_freqs = [150, 250, 350, 450, 550]
    harm_mags = []
    for hf in harm_freqs:
        hi = int(np.argmin(np.abs(freqs - hf)))
        harm_mags.append(P1[hi])
    if fundamental_mag > 1e-9:
        thd = float(np.sqrt(np.sum(np.array(harm_mags) ** 2)) / fundamental_mag * 100)
    else:
        thd = 0.0

    # --- Truncated spectrum ---
    fft_spectrum = P1[: min(500, len(P1))].astype(np.float64)

    return {
        "fundamental_mag": fundamental_mag,
        "rms_value": rms_value,
        "thd": thd,
        "fft_spectrum": fft_spectrum,
    }


def fallback_generate_signal(
    disturbance_type: str,
    params: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-Python signal generator used as MATLAB fallback.

    Returns (t, y) NumPy arrays identical in structure to the MATLAB output.
    """
    duration  = params.get("duration", 0.2)
    fs        = params.get("fs", 10_000)
    amplitude = params.get("amplitude", 1.0)

    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    y = amplitude * np.sin(2 * np.pi * 50 * t)

    dtype = disturbance_type.lower()

    if dtype == "sag":
        depth     = params.get("depth", 0.4)
        sag_start = params.get("sag_start", 0.05)
        sag_end   = params.get("sag_end", 0.15)
        mask = (t >= sag_start) & (t <= sag_end)
        y[mask] *= (1 - depth)

    elif dtype == "swell":
        factor      = params.get("swell_factor", 1.4)
        swell_start = params.get("swell_start", 0.05)
        swell_end   = params.get("swell_end", 0.15)
        mask = (t >= swell_start) & (t <= swell_end)
        y[mask] *= factor

    elif dtype == "harmonic":
        thd_target = params.get("thd_target", 25)
        harm_orders  = [3, 5, 7]
        harm_weights = np.array([0.6, 0.3, 0.1])
        harm_amps    = amplitude * (thd_target / 100) * harm_weights
        for order, amp in zip(harm_orders, harm_amps):
            y += amp * np.sin(2 * np.pi * 50 * order * t)

    elif dtype == "transient":
        trans_time = params.get("trans_time", 0.08)
        trans_mag  = params.get("trans_mag", 3.0) * amplitude
        trans_dur  = params.get("trans_dur", 0.001)   # seconds (0.5-3 ms)
        mask = (t >= trans_time) & (t <= trans_time + trans_dur)
        tau  = max(trans_dur / 3, 1e-6)
        y[mask] += trans_mag * np.exp(-(t[mask] - trans_time) / tau)

    elif dtype in ("flicker", "voltage flicker"):
        flicker_freq  = params.get("flicker_freq", 10.0)   # 1-25 Hz
        flicker_depth = params.get("flicker_depth", 0.10)  # 5-15 % modulation
        modulation    = 1.0 + flicker_depth * np.sin(2 * np.pi * flicker_freq * t)
        y = amplitude * modulation * np.sin(2 * np.pi * 50 * t)

    return t, y
