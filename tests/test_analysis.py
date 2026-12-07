"""Regression tests for power analysis and camera-image processing."""

from pathlib import Path
from typing import TypeAlias

import numpy as np
import pytest
from numpy.typing import NDArray

from image_processing import detect_laser_spot
from numerical_studies import (
    interpolation_convergence, piecewise_linear_si, window_sensitivity,
)
from power_analysis import (
    PowerSeries, calculate_statistics, compute_power_spectrum,
    convert_to_watts, load_power_file, split_into_windows,
    compute_welch_spectrum, match_recordings, outlier_mask,
    robust_statistics,
)

FloatArray: TypeAlias = NDArray[np.float64]


def test_dbm_conversion() -> None:
    """Zero dBm must equal one milliwatt of linear optical power."""
    converted = convert_to_watts(np.array([0.0, -30.0]), "dbm")
    assert np.allclose(converted, [1e-3, 1e-6])


def test_scintillation_index() -> None:
    """Normalized population variance must match an analytical example."""
    samples = np.array([1.0, 3.0], dtype=np.float64)
    stats = calculate_statistics(samples)
    assert stats.mean_w == pytest.approx(2.0)
    assert stats.variance_w2 == pytest.approx(1.0)
    assert stats.scintillation_index == pytest.approx(0.25)


def test_fft_frequency() -> None:
    """The strongest non-DC FFT bin must be the injected sinusoid frequency."""
    sample_rate = 100.0
    t = np.arange(5000, dtype=np.float64) / sample_rate
    power = 1e-5 * (1.0 + 0.1 * np.sin(2 * np.pi * 7 * t))
    series = PowerSeries(t, power, sample_rate, "test")
    spectrum = compute_power_spectrum(series)
    peak = int(np.argmax(spectrum.psd_w2_per_hz[1:]) + 1)
    assert spectrum.frequency_hz[peak] == pytest.approx(7.0, abs=0.02)


def test_windowing() -> None:
    """Non-overlapping 50-second windows must contain 5,000 samples."""
    t = np.arange(11_500, dtype=np.float64) / 100.0
    series = PowerSeries(t, np.full(t.shape, 1e-5), 100.0, "test")
    windows = split_into_windows(series, 50.0)
    assert len(windows) == 2
    assert all(item.statistics.count == 5000 for item in windows)
    assert windows[-1].stop_s == 100.0


def test_laser_spot_on_white_paper() -> None:
    """Red-excess segmentation should locate a colored spot on white paper."""
    height, width = 90, 120
    yy, xx = np.mgrid[:height, :width]
    center_x, center_y = 64.0, 39.0
    spot = np.exp(-((xx - center_x)**2 + (yy - center_y)**2) / (2 * 4.0**2))
    rgb: FloatArray = np.full((height, width, 3), 210.0)
    rgb[:, :, 0] += 45.0 * spot
    rgb[:, :, 1] -= 200.0 * spot
    rgb[:, :, 2] -= 200.0 * spot
    diagnostic = detect_laser_spot(rgb, 0, 0.0, "red-excess")
    found = diagnostic.measurement
    assert found.detected
    assert found.centroid_x_px == pytest.approx(center_x, abs=0.15)
    assert found.centroid_y_px == pytest.approx(center_y, abs=0.15)
    assert found.sigma_x_px > 0.0
    assert found.sigma_y_px > 0.0


def test_missing_laser_spot() -> None:
    """A uniformly white image should not produce a fake centroid."""
    rgb = np.full((50, 50, 3), 210.0, dtype=np.float64)
    result = detect_laser_spot(rgb, 0, 0.0)
    assert not result.measurement.detected
    assert np.isnan(result.measurement.centroid_x_px)


def test_power_file_loader(tmp_path: Path) -> None:
    """A two-column file should use the requested optical-power field."""
    file_path = tmp_path / "test.txt"
    file_path.write_text("time, power\n0.00, -20\n0.01, -21\n0.02, -19\n")
    result = load_power_file(file_path, sample_rate_hz=100, unit="dbm")
    assert len(result.time_s) == 3
    assert result.time_s[-1] == pytest.approx(0.02)
    assert result.power_w[0] == pytest.approx(1e-5)


def test_matched_recordings() -> None:
    """Use the shorter number of complete windows, irrespective of order."""
    t = np.arange(11500, dtype=np.float64) / 100
    day = PowerSeries(t, np.ones(t.size), 100, "day")
    night = PowerSeries(t[:7200], np.ones(7200), 100, "night")
    for pair in ([day, night], [night, day]):
        matched = match_recordings(pair, 50)
        assert all(len(s.power_w) == 5000 for s in matched)
    assert len(day.power_w) == 11500
    assert len(night.power_w) == 7200


def test_iqr_sensitivity() -> None:
    """Flag an extreme sample without modifying the raw data."""
    power = np.array([1., 1., 1., 1., 1., 1., 20.])
    mask = outlier_mask(power)
    assert mask.tolist() == [False] * 6 + [True]
    stats = robust_statistics(power)
    assert stats.flagged_count == 1
    assert stats.retained_scintillation == pytest.approx(0.0)
    assert calculate_statistics(power).scintillation_index > 0
    assert power[-1] == 20


def test_welch_frequency_grid() -> None:
    """Different record lengths use the same segment frequency grid."""
    time = np.arange(15000, dtype=np.float64) / 100
    power = 1e-5 * (1 + 0.2 * np.sin(2 * np.pi * 7 * time))
    a = PowerSeries(time, power, 100, "a")
    b = PowerSeries(time[:10000], power[:10000], 100, "b")
    first, second = compute_welch_spectrum(a), compute_welch_spectrum(b)
    assert np.array_equal(first.frequency_hz, second.frequency_hz)
    assert first.frequency_hz[1] == pytest.approx(0.02)
    peak = np.argmax(first.psd_w2_per_hz[1:]) + 1
    assert first.frequency_hz[peak] == pytest.approx(7.0)


def test_timestamped_mw_loader(tmp_path: Path) -> None:
    """Preserve measured timestamps and interpolate onto a common grid."""
    path = tmp_path / "power.txt"
    path.write_text("Time(s)\tPower (mW)\n0\t1\n0.015\t2\n0.04\t3\n")
    series = load_power_file(path, 50, "mw", 1, time_column=0)
    assert series.raw_time_s is not None
    assert series.raw_power_w is not None
    assert np.allclose(series.raw_time_s, [0, 0.015, 0.04])
    assert np.allclose(series.raw_power_w, [0.001, 0.002, 0.003])
    assert np.allclose(series.time_s, [0, 0.02, 0.04])
    assert series.power_w[1] == pytest.approx(0.0022)


def test_linear_interpolant_exact_si() -> None:
    """Irregular samples of P(t)=1+t on [0,2] have exact SI=1/12."""
    t = np.array([0., 0.1, 0.9, 1.8, 2.])
    assert piecewise_linear_si(t, 1 + t) == pytest.approx(1 / 12)
    assert piecewise_linear_si(t, np.ones(t.size)) == pytest.approx(0)
    with pytest.raises(ValueError):
        piecewise_linear_si(t[::-1], 1 + t)


def test_interpolation_convergence() -> None:
    """Grid error decreases for an analytic ramp at finer resolution."""
    raw_t = np.array([0., 0.13, 0.86, 1.7, 2.])
    raw_p = 1 + raw_t
    t = np.arange(200, dtype=np.float64) / 100
    series = PowerSeries(t, 1 + t, 100, "ramp", raw_t, raw_p)
    rows = interpolation_convergence([series], (10., 50., 400.))
    assert len(rows) == 3
    assert all(p.duration_s == 2 for p in rows)
    assert all(p.reference_si == pytest.approx(1 / 12) for p in rows)
    assert rows[-1].absolute_error < rows[0].absolute_error
    assert rows[-1].relative_error_percent < 0.2


def test_window_sensitivity_common_duration() -> None:
    """All three window sizes use the same 700 seconds with unequal data."""
    t = np.arange(8000, dtype=np.float64) / 10
    day_t = t[:7000]
    day = PowerSeries(day_t, 1 + 0.2 * np.sin(2*np.pi*day_t), 10, "day")
    night = PowerSeries(t, 1 + 0.1 * np.sin(2*np.pi*t), 10, "night")
    rows = window_sensitivity([day, night])
    assert [r.windows_per_recording for r in rows] == [28, 14, 7]
    assert all(r.duration_s == 700 for r in rows)
    assert all(r.mean_ratio == pytest.approx(4) for r in rows)
    assert all(r.median_ratio == pytest.approx(4) for r in rows)


def test_window_sensitivity_short_recording() -> None:
    """Skip unavailable windows without breaking a valid short analysis."""
    t = np.arange(600, dtype=np.float64) / 10
    a = PowerSeries(t, np.ones(t.size), 10, "a")
    b = PowerSeries(t, np.ones(t.size), 10, "b")
    rows = window_sensitivity([a, b])
    assert [r.requested_seconds for r in rows] == [25, 50]
    assert all(r.duration_s == 50 for r in rows)
    assert all(r.first_mean_si == 0 for r in rows)
    assert all(np.isnan(r.mean_ratio) for r in rows)
