"""Publication-style figures and CSV exports for optical analysis."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TypeAlias

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import numpy as np
from numpy.typing import NDArray

from image_processing import BeamMeasurement, FrameDiagnostic
from power_analysis import (
    PowerSeries,
    PowerSpectrum,
    PowerWindow,
    watts_to_dbm, calculate_statistics, match_recordings,
    compute_welch_spectrum, outlier_mask, robust_statistics,
    split_into_windows,
)

matplotlib.use("Agg")

FloatArray: TypeAlias = NDArray[np.float64]
COLORS = ("#B45309", "#2563A6")
plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 13,
    "legend.fontsize": 11, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "figure.titlesize": 17,
})


def _save(fig: Figure, path: Path, source: str = "") -> None:
    """Save a figure to disk and close it to avoid leaking resources.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Fully configured plot.
    path : Path
        Output PNG path.
    source : str, optional
        Provenance footer, especially for synthetic data.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if source:
        fig.text(0.5, 0.012, source, ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _trace(
    ax: Axes, time: FloatArray, values: FloatArray, color: str,
) -> None:
    """Plot all samples or a min/max envelope that preserves extrema.

    Parameters
    ----------
    ax : Axes
        Target plotting axes.
    time, values : FloatArray
        Time coordinates and measured values.
    color : str
        Line or envelope color.
    """
    if len(values) <= 12000:
        ax.plot(time, values, color=color, lw=0.85)
        return
    step = int(np.ceil(len(values) / 6000))
    starts = np.arange(0, len(values), step)
    ends = np.minimum(starts + step - 1, len(values) - 1)
    centers = (time[starts] + time[ends]) / 2
    low = np.minimum.reduceat(values, starts)
    high = np.maximum.reduceat(values, starts)
    ax.fill_between(centers, low, high, color=color, alpha=0.65)
    ax.plot(centers, (low + high) / 2, color=color, lw=0.55)


def _si_scale(ax: Axes, values: FloatArray) -> None:
    """Use a labeled symmetric log scale for extreme SI ranges.

    Parameters
    ----------
    ax : Axes
        Target axes.
    values : FloatArray
        Nonnegative scintillation indices.
    """
    positive = values[values > 0]
    if positive.size and float(np.max(positive)) > (
        100 * float(np.median(positive))
    ):
        ax.set_yscale("symlog", linthresh=float(np.median(positive)) / 10)
        ax.set_ylabel("Scintillation index (symlog scale)")
    else:
        ax.set_ylabel("Scintillation index (dimensionless)")


def plot_power_comparison(
    recordings: list[PowerSeries],
    spectra: list[PowerSpectrum],
    windows: list[list[PowerWindow]],
    folder: Path,
    window_seconds: float = 50.0,
    source: str = "Input power recordings; verify source units.",
) -> None:
    """Create clear figures using full and matched-duration comparisons.

    Parameters
    ----------
    recordings : list[PowerSeries]
        Complete optical-power recordings.
    spectra : list[PowerSpectrum]
        Original full-record FFTs, retained for CSV reporting.
    windows : list[list[PowerWindow]]
        Non-overlapping full-record statistics.
    folder : Path
        Output directory.
    window_seconds : float, optional
        Duration of one statistical and Welch segment.
    source : str, optional
        Data provenance printed on every figure.
    """
    if not recordings or not (len(recordings) == len(spectra)
                              == len(windows)):
        raise ValueError("Recording, spectrum and window counts must agree.")
    matched = match_recordings(recordings, window_seconds)
    common_minutes = len(matched[0].power_w) / (
        60 * matched[0].sample_rate_hz
    )
    colors = [COLORS[i % len(COLORS)] for i in range(len(recordings))]

    fig, axes = plt.subplots(len(recordings), 1, figsize=(11, 7),
                             squeeze=False, sharex=True, sharey=True)
    for ax, series, color in zip(axes[:, 0], recordings, colors):
        raw_time = series.raw_time_s
        raw_power = series.raw_power_w
        original = raw_time is not None and raw_power is not None
        time = (raw_time if raw_time is not None else series.time_s) / 60
        power = raw_power if raw_power is not None else series.power_w
        values = watts_to_dbm(power)
        _trace(ax, time, values, color)
        mask = outlier_mask(power)
        flags = np.flatnonzero(mask)
        step = max(1, int(np.ceil(len(flags) / 6000)))
        shown = flags[::step]
        if shown.size:
            ax.scatter(time[shown], values[shown], s=8, color="#6B21A8",
                       alpha=0.5, label="IQR flags (display sampled)")
        ax.axvline(common_minutes, color="0.3", ls="--",
                   label="End of matched duration")
        duration = (float(time[-1]) if original
                    else len(values) / series.sample_rate_hz / 60)
        ax.set(title=f"{series.label}: {duration:.2f} min | "
                     f"{len(values):,} samples | {len(flags):,} flags",
               ylabel="Power (dBm)")
        ax.grid(alpha=0.2)
        ax.legend(loc="best")
    axes[-1, 0].set_xlabel("Elapsed time (minutes)")
    fig.suptitle("Received optical power | original complete recordings")
    _save(fig, folder / "01_power_vs_time.png", source)

    fig, axes = plt.subplots(len(matched), 1, figsize=(11, 7),
                             squeeze=False, sharex=True, sharey=True)
    for ax, series, color in zip(axes[:, 0], matched, colors):
        values = series.power_w / float(np.mean(series.power_w))
        _trace(ax, series.time_s / 60, values, color)
        ax.axhline(1, color="0.3", ls="--", lw=1)
        ax.set(title=f"{series.label} | {len(values):,} samples",
               ylabel="Power / mean power")
        ax.grid(alpha=0.2)
    axes[-1, 0].set_xlabel("Elapsed time (minutes)")
    fig.suptitle(f"Equal-duration fluctuations | {common_minutes:.2f} min")
    _save(fig, folder / "02_matched_power.png", source)

    fig, ax = plt.subplots(figsize=(10, 6))
    for series, color in zip(matched, colors):
        spec = compute_welch_spectrum(series, window_seconds)
        freq = spec.frequency_hz
        density = spec.psd_w2_per_hz / float(np.mean(series.power_w))**2
        valid = (freq > 0) & (density > 0)
        ax.loglog(freq[valid], density[valid], color=color,
                  label=series.label, lw=1.6)
    df = matched[0].sample_rate_hz / round(
        window_seconds * matched[0].sample_rate_hz
    )
    ax.set(title=f"Welch spectra | matched duration | bin width {df:g} Hz",
           xlabel="Frequency (Hz)", ylabel="Normalized PSD (1/Hz)")
    ax.grid(alpha=0.2, which="both")
    ax.legend()
    _save(fig, folder / "03_welch_spectra.png", source)

    normalized = [
        series.power_w / float(np.mean(series.power_w))
        for series in matched
    ]
    left = min(float(np.percentile(v, 0.5)) for v in normalized)
    right = max(float(np.percentile(v, 99.5)) for v in normalized)
    left = min(left, 1.0)
    right = max(right, 1.0)
    if right <= left:
        left, right = 0.99, 1.01
    bins = np.linspace(left, right, 81)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for series, values, color in zip(matched, normalized, colors):
        counts, _ = np.histogram(values, bins=bins)
        density = counts / (len(values) * np.diff(bins))
        omitted = 100 * (1 - np.sum(counts) / len(values))
        axes[0].stairs(density, bins, color=color, lw=1.8,
                       label=f"{series.label} ({omitted:.2f}% outside)")
        sorted_values = np.sort(values)
        cumulative = np.arange(1, len(values) + 1) / len(values)
        axes[1].step(sorted_values, cumulative, where="post",
                     color=color, lw=1.5, label=series.label)
    axes[0].set(title="Central distribution (shared bins)",
                xlabel="Power / mean power", ylabel="Probability density")
    axes[1].set(title="Empirical CDF (all samples)",
                xlabel="Power / mean power", ylabel="Cumulative probability")
    if max(float(np.max(v)) for v in normalized) > 10:
        axes[1].set_xscale("symlog", linthresh=1)
        axes[1].set_xlabel("Power / mean power (symlog scale)")
    for ax in axes:
        ax.axvline(1, color="0.3", ls="--", lw=1)
        ax.legend(loc="best")
        ax.grid(alpha=0.2)
    fig.suptitle("Relative optical-power distributions | matched duration")
    _save(fig, folder / "04_normalized_distribution.png", source)

    full_si = [
        np.asarray([w.statistics.scintillation_index for w in group])
        for group in windows
    ]
    fig, ax = plt.subplots(figsize=(11, 6))
    for series, group, values, color in zip(
        recordings, windows, full_si, colors
    ):
        window_times = [(w.start_s + w.stop_s) / 120 for w in group]
        ax.plot(window_times, values, "o-", ms=4, lw=1.2, color=color,
                label=f"{series.label} ({len(group)} windows)")
    ax.axvline(common_minutes, color="0.3", ls="--",
               label="End of matched duration")
    _si_scale(ax, np.concatenate(full_si))
    actual_window = (round(window_seconds * matched[0].sample_rate_hz)
                     / matched[0].sample_rate_hz)
    ax.set(title=f"Scintillation over time | {actual_window:g} s windows",
           xlabel="Elapsed time (minutes)")
    ax.legend()
    ax.grid(alpha=0.2)
    _save(fig, folder / "05_scintillation_by_window.png", source)

    count = len(split_into_windows(matched[0], window_seconds))
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=True)
    for ax, data, title in zip(
        axes, [full_si, [v[:count] for v in full_si]],
        ["All complete windows", "Equal-duration windows"],
    ):
        names = [f"{s.label}\nn={len(v)}"
                 for s, v in zip(recordings, data)]
        artists = ax.boxplot(data, tick_labels=names, patch_artist=True,
                             showmeans=True, showfliers=True)
        for box, color in zip(artists["boxes"], colors):
            box.set_facecolor(color)
            box.set_alpha(0.25)
        ax.set_title(title)
        ax.grid(alpha=0.2, axis="y")
    _si_scale(axes[0], np.concatenate(full_si))
    fig.suptitle("Scintillation distribution | median, IQR and outliers")
    _save(fig, folder / "06_scintillation_comparison.png", source)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    positions = np.arange(len(recordings))
    original_power = [s.raw_power_w if s.raw_power_w is not None
                      else s.power_w for s in recordings]
    raw = [calculate_statistics(v).scintillation_index
           for v in original_power]
    sensitivity = [robust_statistics(v) for v in original_power]
    filtered = [r.retained_scintillation for r in sensitivity]
    ax.bar(positions - 0.18, raw, width=0.36, color="#475569",
           label="All samples (primary)")
    ax.bar(positions + 0.18, filtered, width=0.36, color="#A78BFA",
           label="IQR flags excluded (sensitivity only)")
    ax.set_xticks(positions, [
        f"{s.label}\n{r.flagged_percent:.2f}% flagged"
        for s, r in zip(recordings, sensitivity)
    ])
    ax.set(title="Raw sample SI: sensitivity to potential outliers",
           ylabel="Scintillation index (dimensionless)")
    ax.grid(alpha=0.2, axis="y")
    ax.legend()
    _save(fig, folder / "07_outlier_sensitivity.png", source)


def write_power_csv(
    recordings: list[PowerSeries],
    spectra: list[PowerSpectrum],
    windows: list[list[PowerWindow]],
    folder: Path,
    window_seconds: float = 50.0,
) -> None:
    """Export full and matched statistics, window summaries and spectra.

    Parameters
    ----------
    recordings : list[PowerSeries]
        Complete measurements.
    spectra : list[PowerSpectrum]
        Full-record FFT periodograms.
    windows : list[list[PowerWindow]]
        Complete non-overlapping windows.
    folder : Path
        Output directory.
    window_seconds : float, optional
        Window and Welch segment duration.
    """
    folder.mkdir(parents=True, exist_ok=True)
    matched = match_recordings(recordings, window_seconds)
    size = round(recordings[0].sample_rate_hz * window_seconds)
    path = folder / "raw_power_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow([
            "recording", "original_samples", "elapsed_s", "mean_rate_hz",
            "min_dt_s", "median_dt_s", "max_dt_s", "mean_w",
            "sample_based_scintillation", "flagged_count",
            "flagged_percent", "retained_scintillation_sensitivity",
        ])
        for s in recordings:
            t = s.raw_time_s if s.raw_time_s is not None else s.time_s
            v = s.raw_power_w if s.raw_power_w is not None else s.power_w
            dt = np.diff(t)
            elapsed = float(t[-1] - t[0])
            stats = calculate_statistics(v)
            r = robust_statistics(v)
            writer.writerow([
                s.label, len(v), elapsed, (len(v) - 1) / elapsed,
                float(np.min(dt)), float(np.median(dt)), float(np.max(dt)),
                stats.mean_w, stats.scintillation_index, r.flagged_count,
                r.flagged_percent, r.retained_scintillation,
            ])
    path = folder / "power_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow([
            "scope", "recording", "samples", "sample_rate_hz", "duration_s",
            "complete_windows", "trailing_samples", "mean_w", "std_w",
            "variance_w2", "scintillation_index", "minimum_w", "q1_w",
            "median_w", "q3_w", "maximum_w", "iqr_w", "lower_fence_w",
            "upper_fence_w", "flagged_count", "flagged_percent",
            "retained_count", "retained_scintillation_sensitivity",
        ])
        for scope, group in [("full_grid", recordings),
                             ("matched_grid", matched)]:
            for s in group:
                stats = calculate_statistics(s.power_w)
                r = robust_statistics(s.power_w)
                writer.writerow([
                    scope, s.label, stats.count, s.sample_rate_hz,
                    stats.count / s.sample_rate_hz, stats.count // size,
                    stats.count % size, stats.mean_w, stats.std_w,
                    stats.variance_w2, stats.scintillation_index,
                    r.minimum_w, r.q1_w, r.median_w, r.q3_w, r.maximum_w,
                    r.q3_w - r.q1_w, r.lower_w, r.upper_w, r.flagged_count,
                    r.flagged_percent, r.retained_count,
                    r.retained_scintillation,
                ])
    with (folder / "power_windows.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.writer(output)
        writer.writerow([
            "recording", "window_index", "start_s", "end_s", "samples",
            "mean_w", "std_w", "variance_w2", "scintillation_index",
            "in_matched_duration",
        ])
        matched_count = len(matched[0].power_w) // size
        for series, window_group in zip(recordings, windows):
            for i, w in enumerate(window_group):
                stats = w.statistics
                writer.writerow([
                    series.label, i, w.start_s, w.stop_s, stats.count,
                    stats.mean_w, stats.std_w, stats.variance_w2,
                    stats.scintillation_index, i < matched_count,
                ])
    with (folder / "power_spectra.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.writer(output)
        writer.writerow(["method", "recording", "frequency_hz",
                         "normalized_psd_per_hz"])
        for method, group, specs in [
            ("full_fft", recordings, spectra),
            ("matched_welch", matched, [
                compute_welch_spectrum(s, window_seconds) for s in matched
            ]),
        ]:
            for s, spec in zip(group, specs):
                density = spec.psd_w2_per_hz / float(np.mean(s.power_w))**2
                writer.writerows(
                    (method, s.label, f, d)
                    for f, d in zip(spec.frequency_hz, density)
                )


def plot_beam_diagnostics(
    diagnostic: FrameDiagnostic, folder: Path, source: str = "Camera data",
) -> None:
    """Show how the image processor finds the laser spot in one frame.

    Parameters
    ----------
    diagnostic : FrameDiagnostic
        Original frame, extracted signal and selected spot mask.
    folder : Path
        PNG output directory.
    source : str, optional
        Provenance footer.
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
            ax.plot(m.centroid_x_px, m.centroid_y_px, "+", ms=15, mew=2,
                    color="cyan")
    for ax in axes:
        ax.set(xlabel="x (pixels)", ylabel="y (pixels)")
    fig.suptitle("Laser centroid detection (cross marks measured center)")
    fig.tight_layout()
    _save(fig, folder / "01_frame_diagnostic.png", source)


def plot_beam_tracking(
    measurements: list[BeamMeasurement], folder: Path,
    source: str = "Camera data",
) -> None:
    """Plot centroid trajectory, RMS widths and relative brightness.

    Parameters
    ----------
    measurements : list[BeamMeasurement]
        Frame-by-frame results.
    folder : Path
        Output directory for figures.
    source : str, optional
        Provenance footer.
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
    ax.scatter([x[0]], [y[0]], c="red", s=65, marker="x",
               label="First detection")
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="box")
    ax.set(title="Laser centroid trajectory", xlabel="x (pixels)",
           ylabel="y (pixels)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.colorbar(cloud, ax=ax, label="Elapsed time (seconds)")
    fig.tight_layout()
    _save(fig, folder / "02_centroid_trajectory.png", source)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(time, x, label="x centroid (pixels)")
    axes[0].plot(time, y, label="y centroid (pixels)")
    axes[0].set(ylabel="Centroid position (pixels)",
                title="Laser centroid vs. time")
    axes[0].legend()
    axes[1].plot(time, sx, label="RMS x width")
    axes[1].plot(time, sy, label="RMS y width")
    axes[1].set(xlabel="Elapsed time (seconds)", ylabel="RMS width (pixels)")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    _save(fig, folder / "03_position_and_width.png", source)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(time, brightness, lw=1.5, color="#2563A6")
    ax.set(title="Camera-derived integrated laser brightness",
           xlabel="Elapsed time (seconds)",
           ylabel="Integrated relative image signal (camera counts)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    _save(fig, folder / "04_relative_brightness.png", source)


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
    with (folder / "beam_tracking.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.writer(output)
        writer.writerow(["frame", "time_s", "detected", "centroid_x_px",
                         "centroid_y_px", "sigma_x_px", "sigma_y_px",
                         "integrated_camera_signal"])
        for m in measurements:
            writer.writerow([m.frame_index, m.time_s, m.detected,
                             m.centroid_x_px, m.centroid_y_px,
                             m.sigma_x_px, m.sigma_y_px, m.integrated_signal])


def write_beam_summary(
    measurements: list[BeamMeasurement], folder: Path,
) -> None:
    """Export detection rate and RMS centroid displacement in pixels.

    Parameters
    ----------
    measurements : list[BeamMeasurement]
        Per-frame laser measurements, including missed detections.
    folder : Path
        Output directory.
    """
    valid = [m for m in measurements if m.detected]
    wander = float("nan")
    if valid:
        x = np.asarray([m.centroid_x_px for m in valid])
        y = np.asarray([m.centroid_y_px for m in valid])
        wander = float(np.sqrt(np.var(x) + np.var(y)))
    rate = len(valid) / len(measurements) if measurements else 0.0
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "beam_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.writer(output)
        writer.writerow(["frames", "detected", "detection_fraction",
                         "rms_beam_wander_px"])
        writer.writerow([len(measurements), len(valid), rate, wander])
