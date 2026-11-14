"""Publication-style figures and CSV exports for the optical analysis modules."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save plots without a desktop display; suitable for VS Code.

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
from numpy.typing import NDArray

from image_processing import BeamMeasurement, FrameDiagnostic
from power_analysis import (
    PowerSeries,
    PowerSpectrum,
    PowerStatistics,
    PowerWindow,
    watts_to_dbm,
)

FloatArray = NDArray[np.float64]


def _save(fig: Figure, path: Path) -> None:
    """Save a figure to disk and close it to avoid leaking resources.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Fully configured plot.
    path : Path
        Output PNG path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_power_comparison(
    recordings: list[PowerSeries],
    spectra: list[PowerSpectrum],
    windows: list[list[PowerWindow]],
    folder: Path,
) -> None:
    """Generate five comparison plots from one or more optical-power recordings.

    Parameters
    ----------
    recordings : list[PowerSeries]
        Raw power recordings.
    spectra : list[PowerSpectrum]
        FFT-based PSD of each raw recording.
    windows : list[list[PowerWindow]]
        Consecutive-window statistics for each recording.
    folder : Path
        Output directory for PNG figures.

    Returns
    -------
    None
        Saves all figures to ``folder``.
    """
    if not (len(recordings) == len(spectra) == len(windows)):
        raise ValueError("Recordings, spectra, and window summaries must correspond.")
    folder.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(len(recordings), 1, figsize=(11, 3.4 * len(recordings)),
                             squeeze=False, sharex=False)
    for row, series in enumerate(recordings):
        ax = axes[row, 0]
        step = max(1, len(series.power_w) // 18000)
        ax.plot(series.time_s[::step] / 60.0,
                watts_to_dbm(series.power_w[::step]), lw=0.8)
        ax.set(title=f"{series.label}: measured received power",
               xlabel="Elapsed time (minutes)", ylabel="Optical power (dBm)")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    _save(fig, folder / "01_power_vs_time.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    for series, spectrum in zip(recordings, spectra):
        stats = float(np.mean(series.power_w))
        frequencies = spectrum.frequency_hz
        normalized_psd = spectrum.psd_w2_per_hz / stats**2
        valid = frequencies > 0.0
        ax.loglog(frequencies[valid], np.maximum(normalized_psd[valid], 1e-22),
                  label=series.label, lw=0.9)
    ax.set(title="Frequency spectrum of optical-power fluctuations",
           xlabel="Frequency (Hz)",
           ylabel="Normalized power spectral density (1/Hz)")
    ax.grid(alpha=0.25, which="both")
    ax.legend()
    fig.tight_layout()
    _save(fig, folder / "02_fft_spectra.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    for series in recordings:
        normalized = series.power_w / float(np.mean(series.power_w))
        ax.hist(normalized, bins=90, density=True, alpha=0.43,
                label=series.label, histtype="stepfilled")
    ax.set(title="Distribution of normalized received power",
           xlabel="Power / mean power", ylabel="Probability density")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    _save(fig, folder / "03_normalized_power_histogram.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    for series, segment_list in zip(recordings, windows):
        time_min = [(w.start_s + w.stop_s) / 120.0 for w in segment_list]
        si = [w.statistics.scintillation_index for w in segment_list]
        ax.plot(time_min, si, "o-", ms=4.0, label=series.label)
    ax.set(title="Scintillation index in consecutive analysis windows",
           xlabel="Elapsed time (minutes)", ylabel="Scintillation index")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    _save(fig, folder / "04_scintillation_by_window.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    names = [series.label for series in recordings]
    values = [np.array([w.statistics.scintillation_index for w in group],
                       dtype=np.float64) for group in windows]
    ax.boxplot(values, tick_labels=names, showmeans=True)
    ax.set(title="Variation in scintillation index across windows",
           ylabel="Scintillation index")
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    _save(fig, folder / "05_scintillation_comparison.png")


def write_power_csv(
    recordings: list[PowerSeries],
    spectra: list[PowerSpectrum],
    windows: list[list[PowerWindow]],
    folder: Path,
) -> None:
    """Export full-recording statistics, 50-second windows, and FFT estimates.

    Parameters
    ----------
    recordings : list[PowerSeries]
        Analyzed optical-power recordings.
    spectra : list[PowerSpectrum]
        Corresponding FFT results.
    windows : list[list[PowerWindow]]
        Corresponding time-window summaries.
    folder : Path
        Output directory.
    """
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "power_summary.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["recording", "samples", "sample_rate_hz", "mean_w",
                         "std_w", "variance_w2", "scintillation_index"])
        for series in recordings:
            stats: PowerStatistics = _recording_statistics(series)
            writer.writerow([series.label, stats.count, series.sample_rate_hz,
                             stats.mean_w, stats.std_w, stats.variance_w2,
                             stats.scintillation_index])
    with (folder / "power_windows.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["recording", "window_index", "start_s", "end_s",
                         "samples", "mean_w", "std_w", "variance_w2",
                         "scintillation_index"])
        for series, group in zip(recordings, windows):
            for index, window in enumerate(group):
                stats = window.statistics
                writer.writerow([series.label, index, window.start_s, window.stop_s,
                                 stats.count, stats.mean_w, stats.std_w,
                                 stats.variance_w2, stats.scintillation_index])
    with (folder / "power_spectra.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["recording", "frequency_hz", "normalized_psd_per_hz"])
        for series, spec in zip(recordings, spectra):
            mean = float(np.mean(series.power_w))
            for frequency, power in zip(spec.frequency_hz, spec.psd_w2_per_hz):
                writer.writerow([series.label, frequency, power / mean**2])


def _recording_statistics(series: PowerSeries) -> PowerStatistics:
    """Return population statistics for a complete recording.

    Parameters
    ----------
    series : PowerSeries
        Power samples in watts.

    Returns
    -------
    PowerStatistics
        Statistics for all samples.
    """
    from power_analysis import calculate_statistics
    return calculate_statistics(series.power_w)


def plot_beam_diagnostics(diagnostic: FrameDiagnostic, folder: Path) -> None:
    """Show how the image processor finds the laser spot in one frame.

    Parameters
    ----------
    diagnostic : FrameDiagnostic
        Original frame, extracted signal and selected spot mask.
    folder : Path
        PNG output directory.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7))
    axes[0].imshow(np.clip(diagnostic.rgb / 255.0, 0.0, 1.0))
    axes[0].set_title("Original camera frame")
    heat = axes[1].imshow(diagnostic.signal, cmap="inferno")
    axes[1].set_title("Extracted laser signal")
    fig.colorbar(heat, ax=axes[1], fraction=0.046, pad=0.03)
    axes[2].imshow(diagnostic.mask, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Selected spot region")
    m = diagnostic.measurement
    if m.detected:
        for ax in axes:
            ax.plot(m.centroid_x_px, m.centroid_y_px, "+", ms=15, mew=2, color="cyan")
    for ax in axes:
        ax.set(xlabel="x (pixels)", ylabel="y (pixels)")
    fig.suptitle("Laser centroid detection (cross marks measured center)")
    fig.tight_layout()
    _save(fig, folder / "01_frame_diagnostic.png")


def plot_beam_tracking(measurements: list[BeamMeasurement], folder: Path) -> None:
    """Plot centroid trajectory, RMS spot widths, and relative brightness over time.

    Parameters
    ----------
    measurements : list[BeamMeasurement]
        Frame-by-frame results.
    folder : Path
        Output directory for figures.
    """
    valid = [m for m in measurements if m.detected]
    if not valid:
        return
    time = np.array([m.time_s for m in valid])
    x = np.array([m.centroid_x_px for m in valid])
    y = np.array([m.centroid_y_px for m in valid])
    sx = np.array([m.sigma_x_px for m in valid])
    sy = np.array([m.sigma_y_px for m in valid])
    brightness = np.array([m.integrated_signal for m in valid])

    fig, ax = plt.subplots(figsize=(8, 6))
    cloud = ax.scatter(x, y, c=time, cmap="viridis", s=22)
    ax.plot(x, y, lw=0.6, alpha=0.4)
    ax.scatter([x[0]], [y[0]], c="red", s=65, marker="x", label="First detection")
    ax.invert_yaxis()
    ax.set(title="Laser centroid trajectory", xlabel="x (pixels)", ylabel="y (pixels)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.colorbar(cloud, ax=ax, label="Elapsed time (seconds)")
    fig.tight_layout()
    _save(fig, folder / "02_centroid_trajectory.png")

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(time, x, label="x centroid (pixels)")
    axes[0].plot(time, y, label="y centroid (pixels)")
    axes[0].set(ylabel="Centroid position (pixels)", title="Laser centroid vs. time")
    axes[0].legend()
    axes[1].plot(time, sx, label="RMS x width")
    axes[1].plot(time, sy, label="RMS y width")
    axes[1].set(xlabel="Elapsed time (seconds)", ylabel="RMS width (pixels)")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    _save(fig, folder / "03_position_and_width.png")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(time, brightness, lw=1)
    ax.set(title="Camera-derived integrated laser brightness",
           xlabel="Elapsed time (seconds)",
           ylabel="Integrated relative image signal (camera counts)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    _save(fig, folder / "04_relative_brightness.png")


def write_beam_csv(measurements: list[BeamMeasurement], folder: Path) -> None:
    """Write frame measurements to a CSV readable in Python or Excel.

    Parameters
    ----------
    measurements : list[BeamMeasurement]
        One result for each processed camera frame.
    folder : Path
        CSV output directory.
    """
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "beam_tracking.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["frame", "time_s", "detected", "centroid_x_px", "centroid_y_px",
                         "sigma_x_px", "sigma_y_px", "integrated_camera_signal"])
        for m in measurements:
            writer.writerow([m.frame_index, m.time_s, m.detected,
                             m.centroid_x_px, m.centroid_y_px,
                             m.sigma_x_px, m.sigma_y_px, m.integrated_signal])
