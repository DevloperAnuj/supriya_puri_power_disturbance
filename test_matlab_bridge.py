"""
test_matlab_bridge.py
---------------------
Standalone verification script for the MATLAB ↔ Python bridge.

Usage:
    python test_matlab_bridge.py [--type sag|swell|harmonic|normal]

Steps executed:
  1. Start the MATLAB engine.
  2. Generate a disturbance signal via generate_disturbance().
  3. Extract features via extract_features().
  4. Convert the MATLAB struct to a Python dict.
  5. Print all feature fields.
  6. Run the Python classifier on the extracted features.
  7. Quit the engine.

If MATLAB Engine is not installed, the script falls back to the
SciPy-based generators/extractors and reports that.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from python_modules import utils, classifier


def run_with_matlab(disturbance_type: str, params: dict) -> dict | None:
    try:
        import matlab
        import matlab.engine
    except ImportError:
        return None

    print("Starting MATLAB engine…")
    t0 = time.perf_counter()
    eng = matlab.engine.start_matlab()
    eng.addpath(str(Path(__file__).resolve().parent / "matlab_functions"), nargout=0)
    print(f"  Engine started in {time.perf_counter() - t0:.1f} s")

    # Build MATLAB struct from params dict
    matlab_params = eng.struct(
        "duration",    params["duration"],
        "fs",          float(params["fs"]),
        "amplitude",   params.get("amplitude", 1.0),
        "depth",       params.get("depth", 0.4),
        "swell_factor", params.get("swell_factor", 1.4),
        "sag_start",   params.get("sag_start", 0.05),
        "sag_end",     params.get("sag_end", 0.15),
        "swell_start", params.get("swell_start", 0.05),
        "swell_end",   params.get("swell_end", 0.15),
        "thd_target",  params.get("thd_target", 25.0),
    )

    print(f"Generating '{disturbance_type}' signal in MATLAB…")
    t_mat, y_mat = eng.generate_disturbance(disturbance_type, matlab_params, nargout=2)

    t = utils.matlab_array_to_numpy(t_mat)
    y = utils.matlab_array_to_numpy(y_mat)
    print(f"  Signal shape: t={t.shape}, y={y.shape}, "
          f"t_range=[{t[0]:.4f}, {t[-1]:.4f}] s")

    print("Extracting features in MATLAB…")
    feat_mat = eng.extract_features(matlab.double(y.tolist()), nargout=1)
    features = utils.matlab_struct_to_dict(feat_mat)

    eng.quit()
    print("  MATLAB engine quit cleanly.")
    return features


def run_with_scipy(disturbance_type: str, params: dict) -> dict:
    print("Running SciPy fallback pipeline…")
    t, y = utils.fallback_generate_signal(disturbance_type, params)
    print(f"  Signal shape: t={t.shape}, y={y.shape}")
    features = utils.fallback_feature_extraction(y, fs=params["fs"])
    return features


def print_features(features: dict):
    print("\n--- Extracted Features ---")
    for key, val in features.items():
        if isinstance(val, np.ndarray):
            print(f"  {key}: array shape={val.shape}, "
                  f"min={val.min():.6f}, max={val.max():.6f}")
        else:
            print(f"  {key}: {val:.6f}")


def main():
    parser = argparse.ArgumentParser(description="Test MATLAB/SciPy bridge")
    parser.add_argument("--type", default="sag",
                        choices=["sag", "swell", "harmonic", "normal"])
    args = parser.parse_args()

    params = {
        "duration":    0.2,
        "fs":          10_000,
        "amplitude":   1.0,
        "depth":       0.4,
        "swell_factor": 1.4,
        "sag_start":   0.05,
        "sag_end":     0.15,
        "swell_start": 0.05,
        "swell_end":   0.15,
        "thd_target":  25.0,
    }

    print(f"\n=== Power Quality Bridge Test  |  type='{args.type}' ===\n")

    features = run_with_matlab(args.type, params)
    if features is None:
        print("  (matlab.engine not found — using SciPy fallback)")
        features = run_with_scipy(args.type, params)
        engine_used = "SciPy"
    else:
        engine_used = "MATLAB"

    print_features(features)

    print("\n--- Classifier ---")
    label, confidence = classifier.predict_disturbance(features)
    print(f"  Predicted label : {label}")
    print(f"  Confidence      : {confidence:.1%}")
    print(f"  Engine used     : {engine_used}")
    print("\n[PASS] Bridge test completed successfully.")


if __name__ == "__main__":
    main()
