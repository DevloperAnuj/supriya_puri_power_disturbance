"""
feature_selector.py
-------------------
Feature optimisation for dimensionality reduction - Research Objective 3.

Provides:
  - ANOVA F-score ranking  (statistical discriminability per feature)
  - Random Forest importance ranking  (model-based relevance)
  - Cross-validated accuracy vs k-features curve  (finds optimal k)
  - find_optimal_k()  - returns the best k to use in the pipeline

The optimal k found here is saved alongside the model so that the
inference pipeline applies identical feature selection at runtime.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ── feature names (must match generate_dummy_model._simulate_features order) ──
FEATURE_NAMES: list[str] = [
    "fundamental_mag",   # 0  - FFT magnitude at 50 Hz
    "rms_value",         # 1  - Root Mean Square of waveform
    "thd",               # 2  - Total Harmonic Distortion (%)
    "fft_bin_0",         # 3  - DC component
    "fft_bin_1",         # 4  - ~5 Hz bin
    "fft_bin_2",         # 5  - ~10 Hz bin
    "fft_bin_3",         # 6  - ~15 Hz bin
    "fft_bin_4",         # 7  - ~20 Hz bin
    "fft_bin_5",         # 8  - ~25 Hz bin
    "fft_bin_6",         # 9  - ~30 Hz bin
    "fft_bin_7",         # 10 - ~35 Hz bin
    "fft_bin_8",         # 11 - ~40 Hz bin
    "fft_bin_9",         # 12 - ~45 Hz bin
]
N_FEATURES = len(FEATURE_NAMES)


# ---------------------------------------------------------------------------
# ANOVA F-score ranking
# ---------------------------------------------------------------------------

def anova_scores(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute ANOVA F-score and p-value for each feature.

    A high F-score means the feature's mean differs significantly across
    classes - i.e. it is discriminative.

    Returns
    -------
    f_scores : ndarray, shape (n_features,)
    p_values : ndarray, shape (n_features,)
    """
    sel = SelectKBest(f_classif, k="all")
    sel.fit(X, y)
    return sel.scores_, sel.pvalues_


# ---------------------------------------------------------------------------
# RF importance ranking
# ---------------------------------------------------------------------------

def rf_importances(X: np.ndarray, y: np.ndarray, random_state: int = 42) -> np.ndarray:
    """
    Fit a quick Random Forest and return mean-decrease-impurity importances.

    Returns
    -------
    importances : ndarray, shape (n_features,)  sums to 1.0
    """
    rf = RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)
    rf.fit(X, y)
    return rf.feature_importances_


# ---------------------------------------------------------------------------
# Accuracy vs k curve  (finds optimal k)
# ---------------------------------------------------------------------------

def accuracy_vs_k(
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5,
) -> tuple[list[int], list[float], list[float]]:
    """
    For k = 1 .. N_FEATURES run 5-fold CV on
        StandardScaler -> SelectKBest(k) -> RandomForest
    and record mean and std accuracy.

    Returns
    -------
    ks      : list of k values tried
    means   : list of CV mean accuracy for each k
    stds    : list of CV std  accuracy for each k
    """
    ks, means, stds = [], [], []
    for k in range(1, N_FEATURES + 1):
        pipe = Pipeline([
            ("scaler",   StandardScaler()),
            ("selector", SelectKBest(f_classif, k=k)),
            ("clf",      RandomForestClassifier(
                n_estimators=100, max_depth=10,
                random_state=42, n_jobs=-1)),
        ])
        scores = cross_val_score(pipe, X, y, cv=cv,
                                 scoring="accuracy", n_jobs=-1)
        ks.append(k)
        means.append(float(scores.mean()))
        stds.append(float(scores.std()))
    return ks, means, stds


# ---------------------------------------------------------------------------
# Main entry point: find optimal k
# ---------------------------------------------------------------------------

def find_optimal_k(
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5,
    verbose: bool = True,
) -> int:
    """
    Run the full feature-selection analysis and return the optimal k.

    Strategy: pick the smallest k that achieves >= 99.5 % of the
    maximum CV accuracy.  This prefers compact feature sets that are
    easier to interpret and faster at inference - directly addressing
    Research Gap #11 (computational cost).

    Parameters
    ----------
    X, y    : dataset (raw, unscaled features)
    cv      : number of CV folds
    verbose : print the full report

    Returns
    -------
    optimal_k : int
    """
    f_scores, p_values   = anova_scores(X, y)
    importances          = rf_importances(X, y)
    ks, means, stds      = accuracy_vs_k(X, y, cv=cv)

    max_acc    = max(means)
    threshold  = 0.995 * max_acc          # 99.5 % of peak
    optimal_k  = next(k for k, m in zip(ks, means) if m >= threshold)

    if verbose:
        _print_report(f_scores, p_values, importances, ks, means, stds,
                      optimal_k, threshold)

    return optimal_k


def selected_feature_names(X: np.ndarray, y: np.ndarray, k: int) -> list[str]:
    """Return the names of the k features chosen by SelectKBest(f_classif)."""
    sel = SelectKBest(f_classif, k=k).fit(X, y)
    mask = sel.get_support()
    return [n for n, m in zip(FEATURE_NAMES, mask) if m]


# ---------------------------------------------------------------------------
# Internal: formatted console report
# ---------------------------------------------------------------------------

def _print_report(
    f_scores:    np.ndarray,
    p_values:    np.ndarray,
    importances: np.ndarray,
    ks:          list[int],
    means:       list[float],
    stds:        list[float],
    optimal_k:   int,
    threshold:   float,
) -> None:
    sep = "-" * 70

    print(f"\n{sep}")
    print("  FEATURE OPTIMISATION REPORT  (Objective 3)")
    print(sep)

    # --- per-feature table ---
    rank_f  = np.argsort(f_scores)[::-1]
    rank_rf = np.argsort(importances)[::-1]

    print(f"\n  {'#':<4} {'Feature':<20} {'F-score':>10} {'p-value':>10}"
          f"  {'RF import.':>10}  {'F-rank':>7}  {'RF-rank':>7}")
    print(f"  {'-'*4} {'-'*20} {'-'*10} {'-'*10}  {'-'*10}  {'-'*7}  {'-'*7}")
    for i, name in enumerate(FEATURE_NAMES):
        f_rank  = int(np.where(rank_f  == i)[0][0]) + 1
        rf_rank = int(np.where(rank_rf == i)[0][0]) + 1
        print(f"  {i:<4} {name:<20} {f_scores[i]:>10.2f} {p_values[i]:>10.2e}"
              f"  {importances[i]:>10.4f}  {f_rank:>7}  {rf_rank:>7}")

    # --- accuracy vs k ---
    print(f"\n  Accuracy vs number of features (5-fold CV):")
    print(f"  {'k':>4}  {'CV accuracy':>12}  {'std':>8}  {'note'}")
    print(f"  {'-'*4}  {'-'*12}  {'-'*8}  {'-'*20}")
    for k, m, s in zip(ks, means, stds):
        note = "<-- OPTIMAL" if k == optimal_k else ""
        print(f"  {k:>4}  {m:>12.4%}  {s:>8.4%}  {note}")

    # --- selected features ---
    f_sorted  = sorted(range(len(f_scores)), key=lambda i: f_scores[i], reverse=True)
    selected  = f_sorted[:optimal_k]
    print(f"\n  Optimal k = {optimal_k}  "
          f"(smallest k reaching >= {threshold:.4%} of peak accuracy)")
    print(f"  Selected features:")
    for rank, idx in enumerate(selected, 1):
        print(f"    {rank}. {FEATURE_NAMES[idx]:<20}  "
              f"F={f_scores[idx]:.2f}  imp={importances[idx]:.4f}")
    print(sep)
