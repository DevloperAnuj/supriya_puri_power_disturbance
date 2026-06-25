# Power Quality Disturbance Classifier for Microgrid Monitoring

**Thesis:** A Robust Classification Approach for Detection of Power Disturbances for Efficient Monitoring of Microgrid Systems

**Candidate:** Supriya Puri | **Supervisor:** — | **Domain:** Power Systems, Machine Learning, Deep Learning

---

## Table of Contents

1. [Research Objectives](#research-objectives)
2. [Research Gaps Addressed](#research-gaps-addressed)
3. [How Each Objective Was Achieved](#how-each-objective-was-achieved)
4. [Disturbance Taxonomy](#disturbance-taxonomy)
5. [Project Structure](#project-structure)
6. [Quick Start](#quick-start)
7. [Application Tabs](#application-tabs)
8. [Architecture](#architecture)
9. [Model Performance Summary](#model-performance-summary)
10. [Requirements](#requirements)

---

## Research Objectives

The following objectives were defined in the PhD synopsis and are all addressed by this software project (except Objective 6 which requires physical hardware):

| # | Objective | Status |
|---|---|---|
| **Obj 1** | Conduct a comprehensive literature review of power quality disturbances, existing classification approaches, and monitoring challenges in microgrid systems | Completed (synopsis Chapter 2) |
| **Obj 2** | Develop a signal normalisation pipeline to ensure consistent, scale-invariant feature representation across different measurement conditions | Implemented |
| **Obj 3** | Optimise feature selection through dimensionality reduction to identify the most discriminative features while reducing computational overhead | Implemented |
| **Obj 4** | Implement an efficient deep learning approach for end-to-end classification of power quality disturbances without hand-crafted feature engineering | Implemented |
| **Obj 5** | Develop a comparative evaluation framework to benchmark the traditional ML pipeline (Objectives 2+3) against the deep learning approach (Objective 4) | Implemented |
| **Obj 6** | Validate the proposed classification system on a real hardware test bench with physical power quality signal injection | Hardware scope — not in software |

---

## Research Gaps Addressed

| Gap | Description | How Addressed |
|---|---|---|
| **Gap #4** | Existing literature predominantly evaluates only 3–4 disturbance types, leaving transient impulses and voltage flicker under-represented in classification benchmarks | Extended the disturbance taxonomy from 4 to **6 classes**: Normal, Voltage Sag, Voltage Swell, Harmonic Distortion, **Transient**, **Voltage Flicker** |
| **Gap #11** | Most proposed classifiers use all available features without selection, resulting in high inference cost incompatible with real-time microgrid edge hardware | ANOVA-based SelectKBest reduces the feature vector from 13 → 10 (23% reduction) while retaining 99.31% cross-validated accuracy |

---

## How Each Objective Was Achieved

### Objective 2 — Signal Normalisation

**Requirement:** Consistent, scale-invariant feature representation.

**Implementation:**
- `sklearn.preprocessing.StandardScaler` fitted on training data (mean=0, unit variance per feature) is embedded as **Step 1** of a `sklearn.Pipeline` object.
- Because it lives inside the Pipeline, the same fitted scaler is automatically applied at inference — there is no risk of data leakage or forgetting to scale.
- Ensures that features with large numerical ranges (e.g. FFT bin magnitudes ≫ THD %) do not dominate the classifier unfairly.

**Key files:**
- [`python_modules/generate_dummy_model.py`](python_modules/generate_dummy_model.py) — builds and fits `Pipeline([("scaler", StandardScaler()), ...])`
- [`python_modules/classifier.py`](python_modules/classifier.py) — loads the Pipeline; scaling is implicit on every `predict()` call

---

### Objective 3 — Feature Optimisation / Dimensionality Reduction

**Requirement:** Identify the most discriminative features; reduce inference cost.

**Implementation:**
- **ANOVA F-score ranking** (`SelectKBest(f_classif)`) — measures how significantly each feature's mean differs across the 6 classes. High F-score = high discriminability.
- **Random Forest importance ranking** — model-based measure of mean decrease in node impurity. Used as an independent cross-check against the ANOVA ranking.
- **Accuracy-vs-k cross-validation curve** — for k = 1 … 13, a `StandardScaler → SelectKBest(k) → RandomForest` pipeline is evaluated under 5-fold CV. The optimal k is the **smallest k achieving ≥ 99.5% of peak CV accuracy**, directly minimising inference cost without measurable accuracy loss.

**Result:** 13 raw features → **10 selected features** (23% dimensionality reduction), 99.31% 5-fold CV accuracy.

**Key files:**
- [`python_modules/feature_selector.py`](python_modules/feature_selector.py) — `anova_scores()`, `rf_importances()`, `accuracy_vs_k()`, `find_optimal_k()`
- [`python_modules/generate_dummy_model.py`](python_modules/generate_dummy_model.py) — calls `find_optimal_k()` and embeds `SelectKBest(k=optimal)` as Pipeline Step 2

---

### Objective 4 — Deep Learning Approach

**Requirement:** End-to-end classification from raw signal without hand-crafted features.

**Implementation:**
- `PQConvNet` — a 1D Convolutional Neural Network (PyTorch) that takes a **raw 2000-sample voltage waveform** as input and learns its own spectral and temporal features through three Conv1D blocks.

```
Input  (1, 2000)
  └── Conv1D(32, k=16, s=2) → BN → ReLU → MaxPool(4)
  └── Conv1D(64, k=8,  s=1) → BN → ReLU → MaxPool(4)
  └── Conv1D(128, k=4, s=1) → BN → ReLU → AdaptiveAvgPool(16)
  └── Flatten → FC(2048→256) → Dropout(0.4) → FC(256→6)
```

- 575,908 trainable parameters, CPU-only (no GPU required).
- Per-sample peak normalisation to [-1, 1] — the only pre-processing step.
- Trained for 40 epochs with Adam + CosineAnnealingLR scheduler.
- Best validation accuracy: **99.90%** across 6 classes.

**Key files:**
- [`python_modules/cnn_model.py`](python_modules/cnn_model.py) — `PQConvNet` architecture
- [`python_modules/train_cnn.py`](python_modules/train_cnn.py) — training loop, evaluation, saves `models/pq_cnn_model.pt`

---

### Objective 5 — Comparative Evaluation Framework

**Requirement:** Benchmark traditional ML pipeline vs deep learning.

**Implementation:**
- Unified inference interface in `classifier.py` — both backends (`backend="rf"` and `backend="cnn"`) return the same `(label, confidence, all_proba)` tuple, making comparison fair and side-by-side rendering trivial.
- **MODEL COMPARISON tab** in the Streamlit app displays:
  - Grouped bar chart: test accuracy and 5-fold CV accuracy side by side
  - Confusion matrix heatmaps for both models (100 samples per class, held-out seed)
  - Summary table: input type, feature selection method, normalisation strategy, accuracy
  - Feature selection detail table (which of 13 features SelectKBest retained)
  - CNN architecture layer-by-layer breakdown
  - Key findings panel with winner declaration

| Model | Input | Features | Test Acc | CV Acc |
|---|---|---|---|---|
| RF Pipeline (Obj 2+3) | 13 hand-crafted | 10 selected by ANOVA | 99.27% | 99.31% |
| 1D-CNN (Obj 4) | Raw 2000-sample waveform | Learnt by conv layers | 99.90% | — |

**Key files:**
- [`python_modules/classifier.py`](python_modules/classifier.py) — unified dual-backend predict API
- [`main_app.py`](main_app.py) — `comparison_dashboard()`, `_build_confusion_data()`, `_confusion_matrix_fig()`

---

### Gap #4 — Extended Disturbance Taxonomy

Added **Transient** and **Voltage Flicker** to the classification set, bringing the total from 4 to 6 classes:

| Class | Physical Phenomenon | Signal Model |
|---|---|---|
| Normal | Ideal 50 Hz sinusoid | `A·sin(2π·50·t)` |
| Voltage Sag | Temporary under-voltage (10–80% depth, 30–140 ms) | Amplitude multiplied by `(1 − depth)` during event window |
| Voltage Swell | Temporary over-voltage (110–200% factor, 30–140 ms) | Amplitude multiplied by `factor` during event window |
| Harmonic Distortion | Injection of 3rd, 5th, 7th harmonics (8–50% THD) | Additive harmonics at `3·50, 5·50, 7·50` Hz |
| **Transient** | High-amplitude impulse spike (0.5–3 ms, 2–5× peak) | Exponential decay pulse superimposed on fundamental |
| **Voltage Flicker** | Amplitude modulation at flicker frequency (1–25 Hz, 5–15% depth) | `A·[1 + m·sin(2π·f_fl·t)]·sin(2π·50·t)` |

Both models were retrained on all 6 classes. Disturbance probability weights in the live monitor: Normal 50%, Sag 12%, Swell 12%, Harmonic 10%, Transient 8%, Flicker 8%.

---

### Gap #11 — Reduced Computational Cost

- Feature vector reduced from 13 → 10 dimensions (23% fewer inputs to the RF classifier at inference time).
- SelectKBest selection strategy picks the **smallest k that retains ≥ 99.5% of peak accuracy**, explicitly trading unused dimensionality for speed — directly addressing the real-time edge-deployment concern raised in Gap #11.
- The 1D-CNN inference is also lightweight: 575 K parameters, no FFT/RMS/THD pre-processing needed, runs in < 1 ms on CPU.

---

## Disturbance Taxonomy

```
6 Classes  ──┬── Normal
             ├── Voltage Sag
             ├── Voltage Swell
             ├── Harmonic Distortion
             ├── Transient          ← added (Gap #4)
             └── Voltage Flicker    ← added (Gap #4)
```

---

## Project Structure

```
supriya_power_distribution_ml/
│
├── main_app.py                        # Streamlit UI — 4 tabs
│
├── python_modules/
│   ├── classifier.py                  # Unified RF + CNN inference API
│   ├── cnn_model.py                   # PQConvNet 1D-CNN architecture (Obj 4)
│   ├── train_cnn.py                   # CNN training script (Obj 4)
│   ├── feature_selector.py            # ANOVA + RF importance + optimal-k (Obj 3)
│   ├── generate_dummy_model.py        # RF Pipeline training script (Obj 2+3)
│   ├── noise_robustness.py            # SNR sweep evaluation for both models
│   ├── report_export.py               # CSV + PDF report generator (fpdf2)
│   ├── visualizer.py                  # Plotly chart builders
│   └── utils.py                       # Signal generator + SciPy feature extractor
│
├── models/
│   ├── pq_classifier_rf.pkl           # Trained RF Pipeline (StandardScaler+SelectKBest+RF)
│   ├── pq_classifier_rf.meta.json     # RF pipeline metadata (optimal_k, selected features, accuracy)
│   ├── pq_cnn_model.pt                # Trained PQConvNet checkpoint
│   └── pq_cnn_model.meta.json         # CNN metadata (architecture, params, accuracy)
│
└── .streamlit/
    └── config.toml                    # fileWatcherType=poll (suppresses torch.classes warning)
```

---

## Quick Start

### 1. Activate the virtual environment

```bash
# Windows Git Bash
source .venv/Scripts/activate

# Windows CMD
.venv\Scripts\activate.bat
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> Run this with the **same interpreter** you launch the app with (the activated `.venv`). A `ModuleNotFoundError` (e.g. `No module named 'fpdf'`) usually means the app was started with a different Python than the one the packages were installed into.

### 3. Train both models (first run only)

```bash
# RF Pipeline — Objectives 2 + 3
python python_modules/generate_dummy_model.py

# 1D-CNN — Objective 4
python python_modules/train_cnn.py
```

### 4. Launch the app

```bash
streamlit run main_app.py
```

Open [http://localhost:8501](http://localhost:8501).

---

## Application Tabs

| Tab | Purpose |
|---|---|
| **LIVE MONITOR** | Real-time auto-classification at configurable interval (0.5–5 s). Shows all-class probability bar chart, waveform, spectrum, trend, event log, and CSV/PDF export buttons. |
| **MODEL COMPARISON** | Side-by-side RF vs CNN accuracy bar chart, annotated confusion matrix heatmaps, feature selection detail, CNN architecture breakdown, and key findings summary. |
| **NOISE ROBUSTNESS** | On-demand SNR sweep (60 dB → configurable minimum). Overall and per-class accuracy vs SNR curves for both models. Identifies the lowest SNR at which each model stays above 90%. |
| **EXPORT** | Download timestamped CSV (event log) and full PDF report (8 sections: thesis context, pipeline specs, taxonomy, event log table, SNR table, methodology notes). |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit UI (main_app.py)                │
│   LIVE MONITOR │ MODEL COMPARISON │ NOISE ROBUSTNESS │ EXPORT    │
└────────────────┬────────────────────────────────────────────────┘
                 │ auto-tick every N seconds
                 ▼
       _auto_params()  ──►  fallback_generate_signal()
                                      │
                                      ▼
                           Raw voltage waveform (2000 samples)
                                      │
                    ┌─────────────────┴──────────────────┐
                    │                                     │
                    ▼                                     ▼
         fallback_feature_extraction()           PQConvNet (CNN)
         → fundamental_mag, RMS, THD,            peak-normalise
           FFT bins  [13 features]               raw waveform
                    │                                     │
                    ▼                                     │
         RF Pipeline.predict()                            │
         StandardScaler → SelectKBest(k=10)               │
         → RandomForest                                   │
                    │                                     │
                    └─────────────────┬──────────────────┘
                                      ▼
                         (label, confidence, all_proba[6])
                                      │
                                      ▼
                    Live display + Event log + Export
```

---

## Model Performance Summary

### RF Pipeline (StandardScaler → SelectKBest → RandomForest)

| Metric | Value |
|---|---|
| Training samples | 4,800 (800 per class, synthetic) |
| Raw features | 13 (fundamental_mag, rms_value, thd, fft_bin_0 … fft_bin_9) |
| Selected features | 10 (ANOVA F-score, k chosen by ≥99.5% of peak CV rule) |
| Dimensionality reduction | 23% |
| Estimators | 200 trees, max_depth = 10 |
| Test accuracy | 99.27% (6-class) |
| 5-fold CV accuracy | 99.31% ± 0.21% |

### 1D-CNN (PQConvNet)

| Metric | Value |
|---|---|
| Input | Raw 2000-sample waveform (no feature engineering) |
| Architecture | 3× Conv1D blocks + FC head |
| Trainable parameters | 575,908 |
| Training | 40 epochs, Adam, CosineAnnealingLR, batch = 64 |
| Normalisation | Per-sample peak normalisation to [−1, 1] |
| Best validation accuracy | 99.90% (6-class) |

### Noise Robustness (>90% accuracy threshold)

Run the **NOISE ROBUSTNESS** tab and click `[ RUN ROBUSTNESS TEST ]` to generate the per-model SNR degradation curve and see at which SNR each model drops below 90% — a key thesis exhibit for the "robust" claim in the title.

---

## Requirements

- Python 3.13+
- No MATLAB required — all signal generation uses SciPy

Key packages:

| Package | Role |
|---|---|
| `numpy`, `scipy` | Signal generation and feature extraction |
| `scikit-learn` | StandardScaler, SelectKBest, RandomForest, Pipeline |
| `torch` (CPU) | PQConvNet 1D-CNN training and inference |
| `streamlit` | Interactive dashboard |
| `plotly` | Interactive charts |
| `pandas` | Event log tables |
| `joblib` | RF model serialisation |
| `fpdf2` | PDF report generation |
