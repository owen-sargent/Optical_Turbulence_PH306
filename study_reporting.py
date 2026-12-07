"""Plot and export numerical resolution and window sensitivity studies."""

from __future__ import annotations

import csv
from dataclasses import astuple, fields
from pathlib import Path

import matplotlib.pyplot as plt

from numerical_studies import (
    ConvergencePoint, WindowSensitivityPoint, interpolation_convergence,
    window_sensitivity,
)
from plotting import COLORS, _save
from power_analysis import PowerSeries, match_recordings


def run_studies(
    recordings: list[PowerSeries], folder: Path,
    window_seconds: float, source: str,
) -> None:
    """Run additional studies, write CSVs and save two verification figures.

    Parameters
    ----------
    recordings : list[PowerSeries]
        Two complete power recordings on the same grid.
    folder : Path
        Output directory for CSV and PNG files.
    window_seconds : float
        Primary analysis window duration in seconds.
    source : str
        Provenance footer shared with the main analysis figures.

    Notes
    -----
    The existing primary analysis and numerical verification thresholds
    are unchanged. Grid refinement measures integration error relative
    to a linear interpolant; it does not reconstruct missing observations.
    """
    folder.mkdir(parents=True, exist_ok=True)
    matched = match_recordings(recordings, window_seconds)
    rate = matched[0].sample_rate_hz
    duration = len(matched[0].power_w) / rate
    rates = tuple(sorted({25., 50., 100., 200., 400., rate}))
    convergence = interpolation_convergence(recordings, rates, duration)
    sensitivity = window_sensitivity(recordings)
    with (folder / "interpolation_convergence.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow([f.name for f in fields(ConvergencePoint)])
        writer.writerows(astuple(point) for point in convergence)
    with (folder / "window_sensitivity.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow([f.name for f in fields(WindowSensitivityPoint)])
        writer.writerows(astuple(point) for point in sensitivity)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for index, series in enumerate(recordings):
        rows = [p for p in convergence if p.recording == series.label]
        color = COLORS[index % len(COLORS)]
        x = [p.rate_hz for p in rows]
        axes[0].plot(x, [p.grid_si for p in rows], "o-", color=color,
                     label=series.label)
        axes[0].axhline(rows[0].reference_si, ls="--", color=color,
                        alpha=0.7, label=f"{series.label} reference")
        axes[1].plot(x, [p.relative_error_percent for p in rows], "o-",
                     color=color, label=series.label)
        chosen = next(p for p in rows if p.rate_hz == rate)
        print(f"{series.label} {rate:g} Hz grid SI={chosen.grid_si:.8g}, "
              f"reference={chosen.reference_si:.8g}, "
              f"absolute error={chosen.absolute_error:.3g}, "
              f"relative error={chosen.relative_error_percent:.4g}%")
    axes[0].set(title="Grid SI vs. exact linear-interpolant reference",
                ylabel="Scintillation index (dimensionless)")
    axes[1].set(title="Relative integration error",
                ylabel="Absolute relative error (%)")
    axes[1].set_yscale("symlog", linthresh=0.001)
    for ax in axes:
        ax.axvline(rate, ls=":", color="0.4", label="Primary grid")
        ax.set_xscale("log")
        ax.set_xticks(rates, [f"{r:g}" for r in rates])
        ax.set_xlabel("Interpolation grid rate (Hz)")
        ax.grid(alpha=0.2, which="both")
        ax.legend(fontsize=9)
    fig.suptitle(
        f"Interpolation convergence | {convergence[0].duration_s:g} s "
        "common interval"
    )
    _save(fig, folder / "08_interpolation_convergence.png", source)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    if sensitivity:
        x = [p.window_seconds for p in sensitivity]
        labels = [
            f"{p.window_seconds:g} s\nn={p.windows_per_recording}"
            for p in sensitivity
        ]
        axes[0].plot(x, [p.first_mean_si for p in sensitivity], "o-",
                     color=COLORS[0], label=f"{recordings[0].label} mean")
        axes[0].plot(x, [p.first_median_si for p in sensitivity], "s--",
                     color=COLORS[0], label=f"{recordings[0].label} median")
        axes[0].plot(x, [p.second_mean_si for p in sensitivity], "o-",
                     color=COLORS[1], label=f"{recordings[1].label} mean")
        axes[0].plot(x, [p.second_median_si for p in sensitivity], "s--",
                     color=COLORS[1], label=f"{recordings[1].label} median")
        axes[1].plot(x, [p.mean_ratio for p in sensitivity], "o-",
                     label="Ratio of window means")
        axes[1].plot(x, [p.median_ratio for p in sensitivity], "s--",
                     label="Ratio of window medians")
        axes[1].axhline(1, color="0.4", ls=":")
        for ax in axes:
            ax.set_xticks(x, labels)
            ax.legend(fontsize=10)
        for point in sensitivity:
            print(f"{point.window_seconds:g} s windows: "
                  f"{point.windows_per_recording} per recording, "
                  f"{point.duration_s:g} s matched, "
                  f"mean SI ratio={point.mean_ratio:.5g}, "
                  f"median SI ratio={point.median_ratio:.5g}")
        spans = sorted({p.duration_s for p in sensitivity})
        span_label = ", ".join(f"{span:g}" for span in spans)
        fig.suptitle(f"Window-duration sensitivity | {span_label} s matched")
    else:
        for ax in axes:
            ax.text(0.5, 0.5, "No requested window fits both recordings",
                    ha="center", va="center", transform=ax.transAxes)
        fig.suptitle("Window-duration sensitivity | insufficient duration")
    axes[0].set(title="Mean and median windowed SI",
                ylabel="Scintillation index (dimensionless)")
    axes[1].set(title="Ratio of paired summaries",
                ylabel=f"{recordings[0].label} / {recordings[1].label}")
    for ax in axes:
        ax.set_xlabel("Window duration (n = windows per recording)")
        ax.grid(alpha=0.2)
    _save(fig, folder / "09_window_sensitivity.png", source)
