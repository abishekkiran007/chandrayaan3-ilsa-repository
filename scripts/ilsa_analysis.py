"""
ilsa_analysis.py — Full analysis & visualization of real ILSA data
Chandrayaan-3 | ISRO

Real ILSA CSV columns used:
  Time                     → timestamps (UTC)
  xTemp, yTemp, zTemp      → sensor temperatures
  X/Y/Z Coarse Acceleration → coarse seismic readings (m/s²)
  X/Y/Z Fine Acceleration   → fine seismic readings (m/s²)
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import butter, filtfilt, spectrogram, find_peaks

sys.path.insert(0, str(Path(__file__).parent))
from utils import set_plot_style, save_figure, basic_stats, normalize, ISRO_COLORS
from load_data import (load_ilsa,
                       TIME_COL,
                       COARSE_X, COARSE_Y, COARSE_Z,
                       FINE_X,   FINE_Y,   FINE_Z,
                       TEMP_X,   TEMP_Y,   TEMP_Z)


# ── Signal helpers ──────────────────────────────────────────────────────────────
def estimate_sample_rate(df: pd.DataFrame) -> float:
    """Estimate sampling rate (Hz) from Time column."""
    times = df[TIME_COL].dropna()
    if len(times) < 2:
        return 100.0
    deltas = times.diff().dropna().dt.total_seconds()
    median_dt = deltas.median()
    return round(1.0 / median_dt, 2) if median_dt > 0 else 100.0


def bandpass_filter(data: np.ndarray, lowcut: float, highcut: float,
                    fs: float, order: int = 4) -> np.ndarray:
    nyq  = 0.5 * fs
    low  = max(lowcut  / nyq, 1e-6)
    high = min(highcut / nyq, 0.9999)
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, data)


# ── Plot 1: 3-axis Coarse Acceleration waveform ─────────────────────────────────
def plot_coarse_waveform(df: pd.DataFrame):
    set_plot_style()
    fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True)
    fig.suptitle("🌕 ILSA — 3-Axis Coarse Acceleration\nChandrayaan-3 | ISRO  •  2023-08-27",
                 color="#F5C518", fontsize=14, fontweight="bold")

    time   = df[TIME_COL]
    colors = [ISRO_COLORS["secondary"], "#58A6FF", "#3FB950"]
    axes_data = [(COARSE_X, "X-Axis"), (COARSE_Y, "Y-Axis"), (COARSE_Z, "Z-Axis")]

    for ax, (col, label), color in zip(axes, axes_data, colors):
        ax.plot(time, df[col], color=color, linewidth=0.6, alpha=0.85)
        ax.set_ylabel(f"{label}\n(m/s²)", color="#C9D1D9", fontsize=9)
        ax.axhline(0, color="#30363D", linewidth=0.8, linestyle="--")
        mean_val = df[col].mean()
        ax.axhline(mean_val, color="#F5C518", linewidth=0.8, linestyle=":",
                   label=f"Mean: {mean_val:.4f}")
        ax.legend(facecolor="#161B22", edgecolor="#30363D",
                  labelcolor="#C9D1D9", fontsize=8, loc="upper right")

    axes[-1].set_xlabel("Time (UTC)", color="#C9D1D9")
    fig.autofmt_xdate()
    plt.tight_layout()
    save_figure(fig, "ilsa_coarse_waveform.png", subdir="ILSA")
    plt.show()
    print("[Plot 1] Coarse waveform saved.")
    return fig


# ── Plot 2: 3-axis Fine Acceleration waveform ────────────────────────────────────
def plot_fine_waveform(df: pd.DataFrame):
    set_plot_style()
    fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True)
    fig.suptitle("🌕 ILSA — 3-Axis Fine Acceleration\nChandrayaan-3 | ISRO  •  2023-08-27",
                 color="#F5C518", fontsize=14, fontweight="bold")

    time   = df[TIME_COL]
    colors = [ISRO_COLORS["secondary"], "#58A6FF", "#3FB950"]
    axes_data = [(FINE_X, "X Fine"), (FINE_Y, "Y Fine"), (FINE_Z, "Z Fine")]

    for ax, (col, label), color in zip(axes, axes_data, colors):
        ax.plot(time, df[col], color=color, linewidth=0.6, alpha=0.85)
        ax.set_ylabel(f"{label}\n(m/s²)", color="#C9D1D9", fontsize=9)
        ax.axhline(0, color="#30363D", linewidth=0.8, linestyle="--")

    axes[-1].set_xlabel("Time (UTC)", color="#C9D1D9")
    fig.autofmt_xdate()
    plt.tight_layout()
    save_figure(fig, "ilsa_fine_waveform.png", subdir="ILSA")
    plt.show()
    print("[Plot 2] Fine waveform saved.")
    return fig


# ── Plot 3: Spectrogram of Z-axis coarse acceleration ───────────────────────────
def plot_spectrogram(df: pd.DataFrame, fs: float):
    set_plot_style()
    signal = df[COARSE_Z].fillna(0).values

    f, t, Sxx = spectrogram(signal, fs=fs, nperseg=512, noverlap=256)

    fig, ax = plt.subplots(figsize=(15, 5))
    fig.patch.set_facecolor("#0D1117")

    im = ax.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-12),
                       shading="gouraud", cmap="inferno")
    cbar = fig.colorbar(im, ax=ax, label="Power Spectral Density (dB)")
    cbar.ax.yaxis.label.set_color("#C9D1D9")
    cbar.ax.tick_params(colors="#C9D1D9")

    ax.set_ylabel("Frequency (Hz)", color="#C9D1D9")
    ax.set_xlabel("Time (s from start)", color="#C9D1D9")
    ax.set_title("🌕 ILSA — Seismic Spectrogram (Z-Axis Coarse)\nChandrayaan-3 | ISRO",
                 color="#F5C518", fontsize=13, fontweight="bold")
    ax.tick_params(colors="#8B949E")

    plt.tight_layout()
    save_figure(fig, "ilsa_spectrogram.png", subdir="ILSA")
    plt.show()
    print("[Plot 3] Spectrogram saved.")
    return fig


# ── Plot 4: Seismic event detection ─────────────────────────────────────────────
def plot_event_detection(df: pd.DataFrame, threshold_sigma: float = 3.0):
    """Detect spikes in fine Z acceleration as potential seismic events."""
    set_plot_style()
    signal = df[FINE_Z].fillna(0).values
    time   = df[TIME_COL]
    mean, std = np.mean(signal), np.std(signal)
    threshold = mean + threshold_sigma * std

    events = np.abs(signal) > np.abs(threshold)
    event_count = events.sum()

    fig, ax = plt.subplots(figsize=(15, 5))
    ax.plot(time, signal, color="#58A6FF", linewidth=0.6, alpha=0.8, label="Z Fine Acceleration")
    ax.scatter(time[events], signal[events],
               color=ISRO_COLORS["secondary"], s=15, zorder=5,
               label=f"Seismic Events ({event_count} detected)")
    ax.axhline( threshold, color="#FF4444", linestyle="--", linewidth=1,
                label=f"+{threshold_sigma}σ threshold")
    ax.axhline(-np.abs(threshold), color="#FF4444", linestyle="--", linewidth=1)

    ax.set_xlabel("Time (UTC)", color="#C9D1D9")
    ax.set_ylabel("Z Fine Acceleration (m/s²)", color="#C9D1D9")
    ax.set_title("🌕 ILSA — Seismic Event Detection (Z Fine Axis)\nChandrayaan-3 | ISRO",
                 color="#F5C518", fontsize=13, fontweight="bold")
    ax.legend(facecolor="#161B22", edgecolor="#30363D", labelcolor="#C9D1D9", fontsize=9)
    fig.autofmt_xdate()

    plt.tight_layout()
    save_figure(fig, "ilsa_event_detection.png", subdir="ILSA")
    plt.show()
    print(f"[Plot 4] Event detection saved. Detected {event_count} events.")
    return fig


# ── Plot 5: Temperature of sensors over time ────────────────────────────────────
def plot_sensor_temperature(df: pd.DataFrame):
    set_plot_style()
    fig, ax = plt.subplots(figsize=(15, 5))

    time = df[TIME_COL]
    ax.plot(time, df[TEMP_X], color=ISRO_COLORS["secondary"], linewidth=1.2,
            label="X Sensor Temp", alpha=0.85)
    ax.plot(time, df[TEMP_Y], color="#58A6FF",              linewidth=1.2,
            label="Y Sensor Temp", alpha=0.85)
    ax.plot(time, df[TEMP_Z], color="#3FB950",              linewidth=1.2,
            label="Z Sensor Temp", alpha=0.85)

    ax.set_xlabel("Time (UTC)", color="#C9D1D9")
    ax.set_ylabel("Temperature (raw ADC units)", color="#C9D1D9")
    ax.set_title("🌕 ILSA — Sensor Temperature Over Time\nChandrayaan-3 | ISRO",
                 color="#F5C518", fontsize=13, fontweight="bold")
    ax.legend(facecolor="#161B22", edgecolor="#30363D", labelcolor="#C9D1D9")
    fig.autofmt_xdate()

    plt.tight_layout()
    save_figure(fig, "ilsa_sensor_temperature.png", subdir="ILSA")
    plt.show()
    print("[Plot 5] Sensor temperature saved.")
    return fig


# ── Plot 6: Summary dashboard ────────────────────────────────────────────────────
def plot_dashboard(df: pd.DataFrame):
    set_plot_style()
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle("🌕 ILSA — Chandrayaan-3 Seismic Data Dashboard\nDate: 2023-08-27  |  ISRO",
                 color="#F5C518", fontsize=15, fontweight="bold")

    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.3)

    time = df[TIME_COL]

    # Coarse X
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(time, df[COARSE_X], color=ISRO_COLORS["secondary"], linewidth=0.5)
    ax1.set_title("Coarse Acceleration — X", color="#8B949E", fontsize=10)
    ax1.set_ylabel("m/s²", color="#C9D1D9", fontsize=8)

    # Coarse Y
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(time, df[COARSE_Y], color="#58A6FF", linewidth=0.5)
    ax2.set_title("Coarse Acceleration — Y", color="#8B949E", fontsize=10)
    ax2.set_ylabel("m/s²", color="#C9D1D9", fontsize=8)

    # Coarse Z
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(time, df[COARSE_Z], color="#3FB950", linewidth=0.5)
    ax3.set_title("Coarse Acceleration — Z", color="#8B949E", fontsize=10)
    ax3.set_ylabel("m/s²", color="#C9D1D9", fontsize=8)

    # Fine Z
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(time, df[FINE_Z], color="#DDA0DD", linewidth=0.5)
    ax4.set_title("Fine Acceleration — Z", color="#8B949E", fontsize=10)
    ax4.set_ylabel("m/s²", color="#C9D1D9", fontsize=8)

    # Temperature
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.plot(time, df[TEMP_X], color=ISRO_COLORS["secondary"], linewidth=0.8, label="X")
    ax5.plot(time, df[TEMP_Y], color="#58A6FF",              linewidth=0.8, label="Y")
    ax5.plot(time, df[TEMP_Z], color="#3FB950",              linewidth=0.8, label="Z")
    ax5.set_title("Sensor Temperatures", color="#8B949E", fontsize=10)
    ax5.set_ylabel("ADC units", color="#C9D1D9", fontsize=8)
    ax5.legend(fontsize=7, facecolor="#161B22", labelcolor="#C9D1D9", edgecolor="#30363D")

    # Stats table
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.axis("off")
    stats = {
        "Total Samples": f"{len(df):,}",
        "Duration":      f"{(df[TIME_COL].max() - df[TIME_COL].min())}",
        "Max |Coarse X|": f"{df[COARSE_X].abs().max():.4f} m/s²",
        "Max |Coarse Y|": f"{df[COARSE_Y].abs().max():.4f} m/s²",
        "Max |Coarse Z|": f"{df[COARSE_Z].abs().max():.4f} m/s²",
        "Max |Fine Z|":   f"{df[FINE_Z].abs().max():.6f} m/s²",
    }
    y_pos = 0.95
    ax6.text(0.05, y_pos, "📊 Data Statistics", color="#F5C518",
             fontsize=11, fontweight="bold", transform=ax6.transAxes)
    for key, val in stats.items():
        y_pos -= 0.13
        ax6.text(0.05, y_pos, f"{key}:", color="#8B949E",
                 fontsize=9, transform=ax6.transAxes)
        ax6.text(0.55, y_pos, val, color="#C9D1D9",
                 fontsize=9, transform=ax6.transAxes)

    for ax in [ax1, ax2, ax3, ax4, ax5]:
        ax.tick_params(colors="#8B949E", labelsize=7)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    save_figure(fig, "ilsa_dashboard.png", subdir="ILSA")
    plt.show()
    print("[Plot 6] Dashboard saved.")
    return fig


# ── Main runner ─────────────────────────────────────────────────────────────────
def run(filepath: str = None):
    print("\n🌕 ILSA — Chandrayaan-3 Lunar Seismic Analysis")
    print("=" * 50)

    df = load_ilsa(filepath)
    fs = estimate_sample_rate(df)
    print(f"\n📡 Estimated sample rate: {fs} Hz")
    print(f"📅 Time range: {df[TIME_COL].min()} → {df[TIME_COL].max()}")

    # Print basic stats for all acceleration axes
    for col in [COARSE_X, COARSE_Y, COARSE_Z, FINE_X, FINE_Y, FINE_Z]:
        basic_stats(df[col], label=col)

    # Generate all plots
    plot_coarse_waveform(df)
    plot_fine_waveform(df)
    plot_spectrogram(df, fs)
    plot_event_detection(df)
    plot_sensor_temperature(df)
    plot_dashboard(df)

    print("\n✅ All ILSA analysis complete!")
    print("📁 Plots saved to outputs/ILSA/")


if __name__ == "__main__":
    
    run()
