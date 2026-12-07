"""Independent time-integration and window-duration sensitivity studies."""

from __future__ import annotations

from dataclasses import dataclass
from math import lcm

import numpy as np

from power_analysis import FloatArray, PowerSeries, calculate_statistics


@dataclass(frozen=True)
class ConvergencePoint:
    """One grid-resolution comparison with the exact linear interpolant.

    Attributes
    ----------
    recording : str
        Recording label.
    rate_hz : float
        Uniform grid sampling rate.
    duration_s : float
        Common physical comparison duration.
    samples : int
        Number of left-endpoint grid samples.
    reference_si, grid_si : float
        Exact time-integrated and grid-based scintillation indices.
    absolute_error, relative_error_percent : float
        Absolute SI error and relative percent error; the latter is NaN
        when the reference is zero.
    """

    recording: str
    rate_hz: float
    duration_s: float
    samples: int
    reference_si: float
    grid_si: float
    absolute_error: float
    relative_error_percent: float


@dataclass(frozen=True)
class WindowSensitivityPoint:
    """Paired windowed-scintillation statistics at one analysis duration.

    Attributes
    ----------
    requested_seconds, window_seconds : float
        Requested and actual window durations after sample rounding.
    rate_hz, duration_s : float
        Grid rate and common analyzed duration.
    samples_per_window, windows_per_recording : int
        Samples in each complete window and equal window counts.
    first_label, second_label : str
        Recording labels in input order.
    first_mean_si, second_mean_si : float
        Arithmetic means of per-window scintillation indices.
    first_median_si, second_median_si : float
        Medians of per-window scintillation indices.
    mean_ratio, median_ratio : float
        First-to-second ratios, NaN if the denominator is zero.
    """

    requested_seconds: float
    window_seconds: float
    rate_hz: float
    duration_s: float
    samples_per_window: int
    windows_per_recording: int
    first_label: str
    second_label: str
    first_mean_si: float
    second_mean_si: float
    first_median_si: float
    second_median_si: float
    mean_ratio: float
    median_ratio: float


def piecewise_linear_si(time_s: FloatArray, power_w: FloatArray) -> float:
    """Integrate the continuous piecewise-linear power model exactly.

    Parameters
    ----------
    time_s : FloatArray
        Strictly increasing, finite time coordinates in seconds.
    power_w : FloatArray
        Finite, nonnegative power values at the supplied coordinates.

    Returns
    -------
    float
        Time-weighted variance divided by squared time-weighted mean.

    Notes
    -----
    The mean integrates each linear segment by the trapezoid formula.
    For centered endpoint values a and b, the exact integral of the
    squared linear segment is dt * (a*a + a*b + b*b) / 3. Centering
    before integration avoids cancellation for weak fluctuations.
    This reference is exact for the chosen interpolant, not the unknown
    physical signal between measurements.
    """
    t = np.asarray(time_s, dtype=np.float64)
    p = np.asarray(power_w, dtype=np.float64)
    if t.ndim != 1 or p.ndim != 1 or t.shape != p.shape or t.size < 2:
        raise ValueError("Time and power must be equal-length 1D arrays.")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(p)):
        raise ValueError("Time and power must be finite.")
    dt = np.diff(t)
    if np.any(dt <= 0) or np.any(p < 0):
        raise ValueError("Time must increase and power must be nonnegative.")
    duration = float(t[-1] - t[0])
    mean = float(np.sum(dt * (p[:-1] + p[1:]) / 2) / duration)
    if mean <= 0:
        raise ValueError("Time-weighted mean power must be positive.")
    centered = p - mean
    a, b = centered[:-1], centered[1:]
    variance = float(np.sum(dt * (a*a + a*b + b*b) / 3) / duration)
    return variance / mean**2


def _observations(series: PowerSeries) -> tuple[FloatArray, FloatArray]:
    """Return original measurements when available, otherwise grid data.

    Parameters
    ----------
    series : PowerSeries
        Recording, optionally retaining original irregular timestamps.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Elapsed timestamps starting at zero and corresponding power.
    """
    time = series.raw_time_s
    power = series.raw_power_w
    if time is None or power is None:
        time, power = series.time_s, series.power_w
    return np.asarray(time - time[0], dtype=np.float64), power


def interpolation_convergence(
    recordings: list[PowerSeries],
    rates_hz: tuple[float, ...] = (25., 50., 100., 200., 400.),
    max_duration_s: float | None = None,
) -> list[ConvergencePoint]:
    """Compare left-endpoint grid statistics to exact time integration.

    Parameters
    ----------
    recordings : list[PowerSeries]
        Recordings containing original measurements when available.
    rates_hz : tuple[float, ...], optional
        Positive grid rates to compare, in hertz.
    max_duration_s : float or None, optional
        Upper limit on the shared physical comparison interval.

    Returns
    -------
    list[ConvergencePoint]
        One row per recording and grid rate, including numerical errors.

    Notes
    -----
    Use the same leading interval for all recordings and rates. Round
    down to whole seconds when possible so integer-Hz grids cover an
    integer number of samples. Never extrapolate beyond observed times.
    Noninteger rates use every grid point strictly inside the interval.
    """
    if not recordings or not rates_hz:
        raise ValueError("Recordings and grid rates are required.")
    if any(not np.isfinite(rate) or rate <= 0 for rate in rates_hz):
        raise ValueError("Grid rates must be positive and finite.")
    observations = [_observations(s) for s in recordings]
    for time, power in observations:
        piecewise_linear_si(time, power)
    duration = min(float(time[-1]) for time, _ in observations)
    if max_duration_s is not None:
        if not np.isfinite(max_duration_s) or max_duration_s <= 0:
            raise ValueError("Maximum duration must be positive and finite.")
        duration = min(duration, max_duration_s)
    if duration >= 1:
        duration = float(np.floor(duration))
    points: list[ConvergencePoint] = []
    for series, (time, power) in zip(recordings, observations):
        # Add an interpolated boundary exactly at the common end time.
        clipped_time = np.concatenate((time[time < duration], [duration]))
        clipped_power = np.interp(clipped_time, time, power)
        reference = piecewise_linear_si(clipped_time, clipped_power)
        for rate in sorted(set(rates_hz)):
            grid = np.arange(int(np.ceil(duration * rate)),
                             dtype=np.float64) / rate
            grid = grid[grid < duration]
            values = np.interp(grid, time, power)
            estimate = calculate_statistics(values).scintillation_index
            error = abs(estimate - reference)
            relative = 100 * error / reference if reference > 0 else np.nan
            points.append(ConvergencePoint(
                series.label, rate, duration, int(grid.size), reference,
                estimate, error, float(relative),
            ))
    return points


def _window_indices(
    series: PowerSeries, samples: int, count: int,
) -> FloatArray:
    """Calculate complete-window scintillation with vectorized reductions.

    Parameters
    ----------
    series : PowerSeries
        Uniformly sampled power recording.
    samples : int
        Number of samples per window.
    count : int
        Total samples in the shared complete-window subset.

    Returns
    -------
    FloatArray
        Scintillation indices for all complete windows.
    """
    values = series.power_w[:count].reshape(-1, samples)
    means = np.mean(values, axis=1)
    if np.any(means <= 0):
        raise ValueError("Each sensitivity window needs positive mean power.")
    return np.asarray(np.var(values, axis=1) / means**2, dtype=np.float64)


def window_sensitivity(
    recordings: list[PowerSeries],
    durations_s: tuple[float, ...] = (25., 50., 100.),
) -> list[WindowSensitivityPoint]:
    """Compare matched per-window SI at several time scales.

    Parameters
    ----------
    recordings : list[PowerSeries]
        Two recordings on the same uniform sampling grid.
    durations_s : tuple[float, ...], optional
        Requested positive window durations in seconds.

    Returns
    -------
    list[WindowSensitivityPoint]
        Paired means, medians, ratios and sample counts at each usable
        window size. Sizes longer than the shorter recording are skipped.

    Notes
    -----
    Prefer a common leading interval divisible by all usable window
    sizes. If no such complete interval exists, use the largest available
    matched subset for each size and report its actual duration. The
    original 25/50/100-second real-data comparison uses 700 seconds
    for every size. This is sensitivity, not convergence to an exact SI.
    """
    if len(recordings) != 2:
        raise ValueError("Window sensitivity requires two recordings.")
    first, second = recordings
    rate = first.sample_rate_hz
    if not np.isfinite(rate) or rate <= 0 or second.sample_rate_hz != rate:
        raise ValueError("Recordings need the same positive sample rate.")
    if any(not np.isfinite(d) or d <= 0 for d in durations_s):
        raise ValueError("Window durations must be positive and finite.")
    shortest = min(len(first.power_w), len(second.power_w))
    sizes = [(d, round(d * rate)) for d in sorted(set(durations_s))]
    usable = [(d, size) for d, size in sizes if 2 <= size <= shortest]
    if not usable:
        return []
    multiple = lcm(*(size for _, size in usable))
    shared_count = shortest // multiple * multiple
    if shared_count == 0:
        shared_count = shortest
    points: list[WindowSensitivityPoint] = []
    for requested, size in usable:
        count = shared_count // size * size
        first_si = _window_indices(first, size, count)
        second_si = _window_indices(second, size, count)
        mean_a, mean_b = float(np.mean(first_si)), float(np.mean(second_si))
        med_a = float(np.median(first_si))
        med_b = float(np.median(second_si))
        points.append(WindowSensitivityPoint(
            requested, size / rate, rate, count / rate, size, count // size,
            first.label, second.label, mean_a, mean_b, med_a, med_b,
            mean_a / mean_b if mean_b > 0 else float("nan"),
            med_a / med_b if med_b > 0 else float("nan"),
        ))
    return points
