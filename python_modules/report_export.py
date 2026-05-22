"""
report_export.py
----------------
Generates downloadable session reports for the PQ Monitor app.

Exports:
  build_csv(history)        -> bytes  (UTF-8 CSV of event log)
  build_pdf(history, meta)  -> bytes  (PDF thesis-quality report)
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def build_csv(history: list[dict]) -> bytes:
    """Convert the session event-log list to a UTF-8 CSV byte string."""
    import csv
    if not history:
        return b"TIME,DETECTED,CONFIDENCE,RMS,THD %,LATENCY ms\n"
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(history[0].keys()))
    writer.writeheader()
    writer.writerows(history)
    return buf.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------
# PDF export
# ---------------------------------------------------------------------------

def build_pdf(
    history:    list[dict],
    rf_meta:    dict | None = None,
    cnn_meta:   dict | None = None,
    snr_data:   dict | None = None,
) -> bytes:
    """
    Build a PDF session report suitable for thesis appendix evidence.

    Sections:
      1. Title / session header
      2. Model pipeline summary (RF + CNN)
      3. Live session event log table
      4. SNR robustness summary (if available)
      5. Methodology notes
    """
    from fpdf import FPDF

    ts = time.strftime("%Y-%m-%d %H:%M:%S")

    # ── load meta from disk if not provided ──────────────────────────────────
    if rf_meta is None:
        p = _PROJECT_ROOT / "models" / "pq_classifier_rf.meta.json"
        rf_meta = json.loads(p.read_text()) if p.exists() else {}
    if cnn_meta is None:
        p = _PROJECT_ROOT / "models" / "pq_cnn_model.meta.json"
        cnn_meta = json.loads(p.read_text()) if p.exists() else {}

    # ── PDF setup ─────────────────────────────────────────────────────────────
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    # ── helpers ───────────────────────────────────────────────────────────────
    def h1(text: str) -> None:
        pdf.set_font("Helvetica", "B", 15)
        pdf.set_fill_color(20, 20, 20)
        pdf.set_text_color(255, 255, 255)
        pdf.cell(0, 9, text, ln=True, fill=True)
        pdf.set_text_color(0, 0, 0)
        pdf.ln(2)

    def h2(text: str) -> None:
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(30, 100, 30)
        pdf.cell(0, 7, text, ln=True)
        pdf.set_draw_color(30, 100, 30)
        pdf.line(pdf.get_x(), pdf.get_y(), pdf.get_x() + 170, pdf.get_y())
        pdf.set_text_color(0, 0, 0)
        pdf.ln(1)

    def body(text: str) -> None:
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(40, 40, 40)
        pdf.multi_cell(0, 5, text)
        pdf.ln(1)

    def kv(key: str, val: str) -> None:
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(0, 0, 0)
        pdf.cell(55, 5, key + ":", ln=False)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(40, 40, 40)
        pdf.cell(0, 5, val, ln=True)

    def spacer(h: float = 4) -> None:
        pdf.ln(h)

    # ── 1. title ──────────────────────────────────────────────────────────────
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 12, "POWER QUALITY DISTURBANCE MONITOR", ln=True, align="C")
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(0, 6, "Session Analysis Report", ln=True, align="C")
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 5, f"Generated: {ts}", ln=True, align="C")
    pdf.ln(4)
    pdf.set_draw_color(0, 120, 0)
    pdf.set_line_width(0.8)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(5)

    # ── 2. thesis context ─────────────────────────────────────────────────────
    h1("THESIS CONTEXT")
    body(
        "Thesis: A Robust Classification Approach for Detection of Power Disturbances "
        "for Efficient Monitoring of Microgrid Systems.\n"
        "This report provides computational evidence for Research Objectives 2-5 and "
        "Research Gap #4 (expanded disturbance taxonomy) and #11 (reduced dimensionality)."
    )
    spacer()

    # ── 3. model pipeline summary ─────────────────────────────────────────────
    h1("MODEL PIPELINE SUMMARY")

    h2("RF Pipeline  (Objectives 2 + 3)")
    if rf_meta:
        kv("Pipeline steps",    " -> ".join(rf_meta.get("pipeline_steps", [])))
        kv("Raw features",      str(rf_meta.get("n_raw_features", "?")))
        kv("Selected features", str(rf_meta.get("optimal_k", "?")))
        kv("Selected names",    ", ".join(rf_meta.get("selected_features", [])))
        kv("Dim. reduction",
           f"{rf_meta.get('n_raw_features','?')} -> {rf_meta.get('optimal_k','?')} "
           f"({(1 - rf_meta.get('optimal_k',1)/max(rf_meta.get('n_raw_features',1),1))*100:.0f}%)")
        kv("Test accuracy",     f"{rf_meta.get('test_accuracy', 0):.4%}")
        kv("5-fold CV",
           f"{rf_meta.get('cv_accuracy_mean', 0):.4%} "
           f"+/- {rf_meta.get('cv_accuracy_std', 0):.4%}")
    else:
        body("RF model metadata not found.")
    spacer()

    h2("1D-CNN  (Objective 4)")
    if cnn_meta:
        kv("Architecture",    cnn_meta.get("architecture", "?"))
        kv("Input shape",     str(cnn_meta.get("input_shape", "?")))
        kv("Classes",         str(cnn_meta.get("n_classes", "?")))
        kv("Parameters",      f"{cnn_meta.get('n_params', 0):,}")
        kv("Epochs trained",  str(cnn_meta.get("epochs", "?")))
        kv("Normalisation",   cnn_meta.get("normalisation", "?"))
        kv("Best val. acc",   f"{cnn_meta.get('best_val_acc', 0):.4%}")
    else:
        body("CNN model metadata not found.")
    spacer()

    # ── 4. disturbance classes ────────────────────────────────────────────────
    h1("DISTURBANCE TAXONOMY  (Research Gap #4)")
    labels = rf_meta.get("labels", [
        "Normal", "Voltage Sag", "Voltage Swell",
        "Harmonic Distortion", "Transient", "Voltage Flicker",
    ])
    body(f"Total classes: {len(labels)}")
    for i, lbl in enumerate(labels):
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(40, 40, 40)
        pdf.cell(10, 5, f"  {i}.", ln=False)
        pdf.cell(0, 5, lbl, ln=True)
    spacer()

    # ── 5. session event log ──────────────────────────────────────────────────
    h1("LIVE SESSION EVENT LOG")
    if not history:
        body("No events recorded in this session.")
    else:
        body(f"Total events recorded: {len(history)}")
        spacer(2)

        # table header
        cols   = list(history[0].keys())
        widths = [22, 40, 22, 20, 18, 22]
        widths = widths[:len(cols)]

        pdf.set_font("Helvetica", "B", 8)
        pdf.set_fill_color(220, 240, 220)
        pdf.set_text_color(0, 0, 0)
        for col, w in zip(cols, widths):
            pdf.cell(w, 6, col[:12], border=1, fill=True, align="C")
        pdf.ln()

        pdf.set_font("Courier", "", 7)
        pdf.set_fill_color(245, 255, 245)
        for row_i, row in enumerate(history):
            fill = (row_i % 2 == 0)
            for col, w in zip(cols, widths):
                val = str(row.get(col, ""))[:14]
                pdf.cell(w, 5, val, border=1, fill=fill, align="C")
            pdf.ln()
        spacer()

    # ── 6. SNR robustness summary ─────────────────────────────────────────────
    if snr_data:
        h1("NOISE ROBUSTNESS SUMMARY")
        body(f"Samples per class per SNR level: {snr_data.get('n_per_class', '?')}")
        spacer(2)

        snrs     = snr_data.get("snr_levels", [])
        rf_accs  = snr_data["rf"]["accuracies"]
        cnn_accs = snr_data["cnn"]["accuracies"]

        pdf.set_font("Helvetica", "B", 8)
        pdf.set_fill_color(220, 240, 220)
        for hdr, w in [("SNR (dB)", 35), ("RF Acc %", 40), ("CNN Acc %", 40), ("Delta", 35)]:
            pdf.cell(w, 6, hdr, border=1, fill=True, align="C")
        pdf.ln()

        pdf.set_font("Courier", "", 8)
        for i, snr in enumerate(snrs):
            rf_v  = rf_accs[i]
            cnn_v = cnn_accs[i]
            delta = f"{(cnn_v - rf_v)*100:+.1f}%" if rf_v is not None and cnn_v is not None else "N/A"
            fill  = (i % 2 == 0)
            pdf.set_fill_color(245, 255, 245)
            pdf.cell(35, 5, str(snr), border=1, fill=fill, align="C")
            pdf.cell(40, 5, f"{rf_v*100:.1f}%" if rf_v else "N/A", border=1, fill=fill, align="C")
            pdf.cell(40, 5, f"{cnn_v*100:.1f}%" if cnn_v else "N/A", border=1, fill=fill, align="C")
            pdf.cell(35, 5, delta, border=1, fill=fill, align="C")
            pdf.ln()
        spacer()

    # ── 7. methodology notes ──────────────────────────────────────────────────
    h1("METHODOLOGY NOTES")
    body(
        "Signal generation: synthetic 0.2 s, 50 Hz sinusoidal waveforms at 10 kHz sampling "
        "rate with class-specific perturbations (sag, swell, harmonic injection, impulse "
        "transient, amplitude-modulated flicker) plus AWGN at ~40 dB SNR.\n\n"
        "RF Pipeline: StandardScaler (zero-mean, unit-variance) -> "
        "SelectKBest (ANOVA F-score, k=optimal) -> RandomForestClassifier "
        "(200 trees, max_depth=10). Optimal k chosen as the smallest k reaching "
        ">=99.5% of peak 5-fold cross-validated accuracy.\n\n"
        "1D-CNN: Three Conv1D blocks (32/64/128 filters) with BatchNorm, ReLU, "
        "pooling -> AdaptiveAvgPool(16) -> FC(256) -> FC(n_classes). "
        "Per-sample peak normalisation applied to raw waveform input. "
        "Trained with Adam + CosineAnnealingLR for 40 epochs.\n\n"
        "Software stack: Python 3.13, scikit-learn, PyTorch (CPU), SciPy, Streamlit, Plotly."
    )

    # ── output ────────────────────────────────────────────────────────────────
    return pdf.output()
