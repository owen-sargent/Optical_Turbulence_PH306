"""Quantitative numerical verification independent of experimental data."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from image_processing import detect_laser_spot
from power_analysis import (
    PowerSeries, calculate_statistics, compute_power_spectrum,
    compute_welch_spectrum,
)


def run_validation(output: Path) -> None:
    """Print and save numerical checks against known analytical values.

    Parameters
    ----------
    output : Path
        Directory for the verification CSV.

    Raises
    ------
    RuntimeError
        If any numerical check exceeds its absolute tolerance.
    """
    rate = 100.0
    time = np.arange(5000, dtype=np.float64) / rate
    amplitude = 0.2
    frequency = 7.0
    power = 1e-5 * (1 + amplitude * np.sin(2 * np.pi * frequency * time))
    series = PowerSeries(time, power, rate, "Verification")
    fft = compute_power_spectrum(series)
    welch = compute_welch_spectrum(series)
    fft_peak = float(fft.frequency_hz[1 + np.argmax(fft.psd_w2_per_hz[1:])])
    welch_peak = float(
        welch.frequency_hz[1 + np.argmax(welch.psd_w2_per_hz[1:])]
    )
    yy, xx = np.mgrid[:90, :120]
    cx, cy = 64.0, 39.0
    spot = np.exp(-((xx - cx)**2 + (yy - cy)**2) / 32.0)
    rgb = np.full((90, 120, 3), 210.0, dtype=np.float64)
    rgb[:, :, 0] += 45 * spot
    rgb[:, :, 1] -= 200 * spot
    rgb[:, :, 2] -= 200 * spot
    beam = detect_laser_spot(rgb, 0, 0.0).measurement
    checks = [
        ("Constant power SI", 0.0,
         calculate_statistics(np.ones(5000)).scintillation_index, 1e-12),
        ("Sinusoidal SI", amplitude**2 / 2,
         calculate_statistics(power).scintillation_index, 1e-12),
        ("FFT peak (Hz)", frequency, fft_peak, 0.02),
        ("Welch peak (Hz)", frequency, welch_peak, 0.02),
        ("Centroid x (px)", cx, beam.centroid_x_px, 0.15),
        ("Centroid y (px)", cy, beam.centroid_y_px, 0.15),
    ]
    output.mkdir(parents=True, exist_ok=True)
    all_checks_ok = True
    with (output / "verification.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["check", "expected", "computed", "absolute_error",
                         "tolerance", "check_success"])
        for name, expected, computed, tolerance in checks:
            error = abs(computed - expected)
            ok = bool(np.isfinite(error) and error <= tolerance)
            all_checks_ok = all_checks_ok and ok
            writer.writerow([name, expected, computed, error, tolerance, ok])
            status = "PASS" if ok else "FAIL"
            print(f"{name}: expected={expected:.8g}, "
                  f"computed={computed:.8g}, error={error:.3g} "
                  f"(tolerance={tolerance:g}) [{status}]")
    if not all_checks_ok:
        raise RuntimeError("One or more numerical verification checks failed.")
