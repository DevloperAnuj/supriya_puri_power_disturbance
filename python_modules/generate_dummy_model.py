"""
generate_dummy_model.py
-----------------------
Trains the full 3-step sklearn Pipeline:

    StandardScaler -> SelectKBest(ANOVA, k=optimal) -> RandomForest

and saves it to models/pq_classifier_rf.pkl.

Research objectives addressed:
  Obj 2 - signal normalisation (StandardScaler)
  Obj 3 - feature optimisation / dimensionality reduction (SelectKBest)

Run once before launching the Streamlit app:
    python python_modules/generate_dummy_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from python_modules.feature_selector import (
    FEATURE_NAMES,
    find_optimal_k,
    selected_feature_names,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LABELS = [
    "Normal",
    "Voltage Sag",
    "Voltage Swell",
    "Harmonic Distortion",
    "Transient",
    "Voltage Flicker",
]
N_SAMPLES_PER_CLASS = 800
FS                  = 10_000
DURATION            = 0.2
N_BINS              = 10


# ---------------------------------------------------------------------------
# Synthetic feature generation  (mirrors utils.fallback_feature_extraction)
# ---------------------------------------------------------------------------

def _simulate_features(label: str, rng: np.random.Generator) -> np.ndarray:
    """Feature layout (length 13):
      [fundamental_mag, rms_value, thd, fft_bin_0 .. fft_bin_9]
    """
    n         = int(FS * DURATION)
    t         = np.linspace(0, DURATION, n, endpoint=False)
    amplitude = rng.uniform(0.95, 1.05)

    y = amplitude * np.sin(2 * np.pi * 50 * t)

    if label == "Voltage Sag":
        depth = rng.uniform(0.10, 0.80)
        mask  = (t >= rng.uniform(0.03, 0.07)) & (t <= rng.uniform(0.13, 0.18))
        y[mask] *= (1.0 - depth)

    elif label == "Voltage Swell":
        factor = rng.uniform(1.10, 2.00)
        mask   = (t >= rng.uniform(0.03, 0.07)) & (t <= rng.uniform(0.13, 0.18))
        y[mask] *= factor

    elif label == "Harmonic Distortion":
        thd_frac = rng.uniform(0.08, 0.50)
        for order, weight in zip([3, 5, 7], [0.6, 0.3, 0.1]):
            y += amplitude * thd_frac * weight * np.sin(2 * np.pi * 50 * order * t)

    elif label == "Transient":
        trans_time = rng.uniform(0.04, 0.16)
        trans_mag  = rng.uniform(2.0, 5.0) * amplitude
        trans_dur  = rng.uniform(0.0005, 0.003)   # 0.5 ms - 3 ms
        mask = (t >= trans_time) & (t <= trans_time + trans_dur)
        tau  = trans_dur / 3
        y[mask] += trans_mag * np.exp(-(t[mask] - trans_time) / tau)

    elif label == "Voltage Flicker":
        flicker_freq  = rng.uniform(1.0, 25.0)
        flicker_depth = rng.uniform(0.05, 0.15)
        modulation    = 1.0 + flicker_depth * np.sin(2 * np.pi * flicker_freq * t)
        y = amplitude * modulation * np.sin(2 * np.pi * 50 * t)

    y += rng.normal(0, 0.01, size=n)           # ~40 dB SNR noise

    Y  = np.fft.rfft(y)
    P1 = np.abs(Y) / n
    P1[1:-1] *= 2
    freqs = np.fft.rfftfreq(n, d=1.0 / FS)

    idx50           = int(np.argmin(np.abs(freqs - 50)))
    fundamental_mag = float(P1[idx50])
    rms_value       = float(np.sqrt(np.mean(y ** 2)))

    harm_mags = [P1[int(np.argmin(np.abs(freqs - hf)))] for hf in [150,250,350,450,550]]
    thd = float(
        np.sqrt(np.sum(np.array(harm_mags)**2)) / fundamental_mag * 100
        if fundamental_mag > 1e-9 else 0.0
    )

    return np.concatenate([[fundamental_mag, rms_value, thd], P1[:N_BINS]])


# ---------------------------------------------------------------------------
# Training pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    rng = np.random.default_rng(seed=42)
    sep = "=" * 65

    print(sep)
    print("  POWER QUALITY CLASSIFIER  -  TRAINING")
    print(sep)

    # ── 1. generate dataset ───────────────────────────────────────────────
    X_list, y_list = [], []
    for class_idx, label in enumerate(LABELS):
        print(f"  Generating {N_SAMPLES_PER_CLASS} samples for '{label}' ...")
        for _ in range(N_SAMPLES_PER_CLASS):
            X_list.append(_simulate_features(label, rng))
            y_list.append(class_idx)

    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list, dtype=int)
    print(f"\n  Dataset : {X.shape[0]} samples  x  {X.shape[1]} raw features")

    # ── 2. train / test split ─────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # ── 3. OBJECTIVE 3: feature optimisation ─────────────────────────────
    print(f"\n  Running feature optimisation (ANOVA F-score + RF importance) ...")
    print(f"  This will test k = 1 .. {X.shape[1]} features via 5-fold CV.\n")

    optimal_k   = find_optimal_k(X_train, y_train, cv=5, verbose=True)
    sel_names   = selected_feature_names(X_train, y_train, optimal_k)

    # ── 4. build 3-step pipeline ──────────────────────────────────────────
    print(f"\n{sep}")
    print("  BUILDING FINAL PIPELINE")
    print(sep)
    print(f"  Step 1  StandardScaler    - normalise all {X.shape[1]} features")
    print(f"  Step 2  SelectKBest(k={optimal_k:2d}) - keep top {optimal_k} by ANOVA F-score")
    print(f"  Step 3  RandomForest      - 200 trees, max_depth=10")
    print(f"\n  Selected features: {sel_names}")

    pipeline = Pipeline([
        ("scaler",   StandardScaler()),
        ("selector", SelectKBest(f_classif, k=optimal_k)),
        ("clf",      RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        )),
    ])

    # ── 5. fit ────────────────────────────────────────────────────────────
    pipeline.fit(X_train, y_train)

    # ── 6. evaluate ───────────────────────────────────────────────────────
    # baseline: all-features pipeline (no selector)
    baseline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    RandomForestClassifier(
            n_estimators=200, max_depth=10,
            random_state=42, n_jobs=-1)),
    ])
    baseline.fit(X_train, y_train)

    acc_base     = baseline.score(X_test, y_test)
    acc_selected = pipeline.score(X_test, y_test)
    cv_base      = cross_val_score(baseline,  X, y, cv=5, n_jobs=-1)
    cv_selected  = cross_val_score(pipeline,  X, y, cv=5, n_jobs=-1)

    print(f"\n  Accuracy comparison (test split):")
    print(f"  {'Model':<30} {'Test acc':>10}  {'5-fold CV':>12}")
    print(f"  {'-'*30} {'-'*10}  {'-'*12}")
    print(f"  {'All 13 features (baseline)':<30} {acc_base:>10.4%}  "
          f"{cv_base.mean():>6.4%}+/-{cv_base.std():.4%}")
    print(f"  {f'Top {optimal_k} features (selected)':<30} {acc_selected:>10.4%}  "
          f"{cv_selected.mean():>6.4%}+/-{cv_selected.std():.4%}")

    reduction = (1 - optimal_k / X.shape[1]) * 100
    print(f"\n  Dimensionality reduction: {X.shape[1]} -> {optimal_k} features "
          f"({reduction:.0f}% reduction)")

    # per-class report on selected pipeline
    y_pred = pipeline.predict(X_test)
    print(f"\n  Classification report ({optimal_k}-feature pipeline, test split):")
    print(classification_report(y_test, y_pred, target_names=LABELS, digits=4))

    # confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("  Confusion matrix (rows=true, cols=predicted):")
    hdr = "  " + "  ".join(f"{l[:8]:>10}" for l in LABELS)
    print(hdr)
    for i, row in enumerate(cm):
        print(f"  {LABELS[i][:8]:>10}  " + "  ".join(f"{v:>10}" for v in row))

    # ── 7. save ───────────────────────────────────────────────────────────
    model_path = Path(__file__).resolve().parent.parent / "models" / "pq_classifier_rf.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    # also save metadata (optimal_k, selected feature names) for reference
    meta_path = model_path.with_suffix(".meta.json")
    import json
    meta = {
        "pipeline_steps": ["StandardScaler", f"SelectKBest(k={optimal_k})", "RandomForest"],
        "n_raw_features": int(X.shape[1]),
        "optimal_k": int(optimal_k),
        "selected_features": sel_names,
        "all_feature_names": FEATURE_NAMES,
        "labels": LABELS,
        "test_accuracy": float(acc_selected),
        "cv_accuracy_mean": float(cv_selected.mean()),
        "cv_accuracy_std": float(cv_selected.std()),
    }
    meta_path.write_text(json.dumps(meta, indent=2))

    print(f"\n  Pipeline saved -> {model_path}")
    print(f"  Metadata saved -> {meta_path}")
    print(sep)


if __name__ == "__main__":
    main()
