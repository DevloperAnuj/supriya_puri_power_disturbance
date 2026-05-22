"""
visualizer.py
-------------
Plotly-based visualisation helpers.  Each function returns a
plotly.graph_objects.Figure ready to pass to st.plotly_chart().
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go


# Colour palette (matches a professional power-systems look)
_SIGNAL_COLOR    = "#1f77b4"   # blue  – signal trace
_ANOMALY_COLOR   = "rgba(255, 80, 80, 0.18)"  # semi-transparent red fill
_ANOMALY_BORDER  = "rgba(255, 80, 80, 0.8)"
_SPECTRUM_COLOR  = "#2ca02c"   # green – spectrum bars
_PEAK_COLOR      = "#d62728"   # red   – annotated peaks


def plot_time_domain(
    t: np.ndarray,
    y: np.ndarray,
    disturbance_region: tuple[float, float] | None = None,
    title: str = "Voltage Signal — Time Domain",
) -> go.Figure:
    """Plot the voltage waveform with an optional shaded anomaly region.

    Parameters
    ----------
    t : 1-D array
        Time values in seconds.
    y : 1-D array
        Voltage samples (p.u.).
    disturbance_region : (t_start, t_end) or None
        If provided, shades the anomaly window in red.
    title : str
        Chart title.
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=t * 1000,   # convert to ms for readability
        y=y,
        mode="lines",
        name="Voltage",
        line=dict(color=_SIGNAL_COLOR, width=1.5),
    ))

    if disturbance_region is not None:
        t_start_ms, t_end_ms = disturbance_region[0] * 1000, disturbance_region[1] * 1000
        fig.add_vrect(
            x0=t_start_ms,
            x1=t_end_ms,
            fillcolor=_ANOMALY_COLOR,
            line=dict(color=_ANOMALY_BORDER, width=1.5, dash="dash"),
            annotation_text="Disturbance",
            annotation_position="top left",
            annotation=dict(font_size=11, font_color=_PEAK_COLOR),
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        xaxis=dict(title="Time (ms)", showgrid=True, gridcolor="#e0e0e0"),
        yaxis=dict(title="Voltage (p.u.)", showgrid=True, gridcolor="#e0e0e0"),
        plot_bgcolor="#fafafa",
        paper_bgcolor="#ffffff",
        height=350,
        margin=dict(l=50, r=20, t=50, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_frequency_domain(
    freq: np.ndarray,
    magnitude: np.ndarray,
    fs: int = 10_000,
    title: str = "Voltage Spectrum — Frequency Domain",
) -> go.Figure:
    """Plot the one-sided FFT magnitude spectrum with harmonic peaks annotated.

    Parameters
    ----------
    freq : 1-D array
        Frequency bins (Hz).
    magnitude : 1-D array
        Corresponding FFT magnitudes (p.u.).
    fs : int
        Sampling frequency (used to set x-axis upper limit to fs/2).
    title : str
        Chart title.
    """
    # Limit display to 600 Hz to keep harmonic peaks visible
    max_display_hz = min(600, fs / 2)
    mask = freq <= max_display_hz

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=freq[mask],
        y=magnitude[mask],
        name="Magnitude",
        marker=dict(color=_SPECTRUM_COLOR, opacity=0.75),
        width=np.diff(freq[mask]).mean() if mask.sum() > 1 else 1.0,
    ))

    # Annotate standard harmonic peaks
    harmonic_freqs = [50, 150, 250, 350]
    harmonic_names = ["1st (50 Hz)", "3rd (150 Hz)", "5th (250 Hz)", "7th (350 Hz)"]
    for hf, hname in zip(harmonic_freqs, harmonic_names):
        if hf > max_display_hz:
            continue
        idx = int(np.argmin(np.abs(freq - hf)))
        if idx < len(magnitude):
            fig.add_annotation(
                x=float(freq[idx]),
                y=float(magnitude[idx]),
                text=hname,
                showarrow=True,
                arrowhead=2,
                arrowcolor=_PEAK_COLOR,
                font=dict(size=10, color=_PEAK_COLOR),
                yshift=8,
            )

    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        xaxis=dict(title="Frequency (Hz)", showgrid=True, gridcolor="#e0e0e0",
                   range=[0, max_display_hz]),
        yaxis=dict(title="Magnitude (p.u.)", showgrid=True, gridcolor="#e0e0e0"),
        plot_bgcolor="#fafafa",
        paper_bgcolor="#ffffff",
        height=350,
        margin=dict(l=50, r=20, t=50, b=50),
        bargap=0.1,
    )
    return fig


def build_freq_axis(n_samples: int, fs: int = 10_000) -> np.ndarray:
    """Return the one-sided frequency axis matching rfftfreq for n_samples."""
    return np.fft.rfftfreq(n_samples, d=1.0 / fs)
