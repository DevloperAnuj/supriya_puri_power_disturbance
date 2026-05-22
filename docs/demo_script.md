# Live Demo Narrative — Power Quality Disturbance Classifier

## Opening (1 min)

> "Power quality problems — sags, swells, harmonics — are a constant challenge in microgrids.
> A voltage sag lasting just 50 ms can trip sensitive industrial drives. Today I'll show you
> a real-time detection system that uses MATLAB for physics-accurate signal generation and
> feature extraction, paired with a Python Random Forest classifier, all wrapped in an
> interactive Streamlit dashboard."

## Act 1 — Normal Signal (2 min)

1. Select **Normal** from the dropdown.
2. Click **Analyze**.
3. Point out: flat RMS ≈ 0.707 pu, THD ≈ 0%, confidence near 100%.

## Act 2 — Voltage Sag (3 min)

1. Select **Voltage Sag**, set depth to 40%, duration 0.1 s.
2. Click **Analyze**.
3. Highlight the shaded anomaly region in the time-domain plot.
4. Note: RMS drops, FFT fundamental dips, classifier labels "Voltage Sag" with high confidence.

## Act 3 — Harmonic Distortion (3 min)

1. Select **Harmonic**, set THD target to 25%.
2. Click **Analyze**.
3. Show frequency-domain plot — visible spikes at 150 Hz, 250 Hz, 350 Hz (3rd, 5th, 7th).
4. Classifier correctly identifies "Harmonic Distortion".

## Act 4 — History & Comparison (1 min)

1. Run sag, swell, harmonic in sequence.
2. Scroll down to the **Detection History** table — show all 3 recent detections side-by-side.

## Closing (1 min)

> "The architecture is modular — swap out the Random Forest for a neural network,
> or plug in real PMU data instead of synthetic signals.
> MATLAB handles the domain-accurate signal physics; Python handles the ML pipeline.
> Detection latency is under 50 ms per classification."

---

## Backup Plan

If MATLAB Engine fails to start on the demo machine:
- The app automatically activates **SciPy fallback mode** (banner shown in sidebar).
- All classification and visualisation continue to work — only signal generation
  switches to a pure-Python implementation.
