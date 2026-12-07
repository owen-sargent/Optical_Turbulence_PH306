"""Import and analyze optical-power measurements from a free-space laser link.

This module has no plotting or command-line dependencies. Its calculations
can be reused with calibrated camera-derived intensity measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias
import re

import numpy as np
from numpy.typing import NDArray
from scipy.signal import welch

FloatArray: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True)
class PowerSeries:
    """A uniformly sampled optical-power recording.

    Attributes
    ----------
    time_s : FloatArray
        Seconds since the start of the recording.
    power_w : FloatArray
        Received optical power in linear watts.
    sample_rate_hz : float
        Samples per second.
    label : str
        Human-readable recording label.
    raw_time_s, raw_power_w : FloatArray or None
        Original irregular timestamps and linear power, if supplied.
    """

    time_s: FloatArray
    power_w: FloatArray
    sample_rate_hz: float
    label: str
    raw_time_s: FloatArray | None = None
    raw_power_w: FloatArray | None = None


@dataclass(frozen=True)
class PowerStatistics:
    """Population statistics for one optical-power recording or time window.

    Attributes
    ----------
    mean_w : float
        Mean received power, in watts.
    std_w : float
        Population standard deviation of power, in watts.
    variance_w2 : float
        Population variance of power, in squared watts.
    scintillation_index : float
        Population variance divided by the squared mean power.
    count : int
        Number of included samples.
    """

    mean_w: float
    std_w: float
    variance_w2: float
    scintillation_index: float
    count: int


@dataclass(frozen=True)
class PowerWindow:
    """Summary of one consecutive time window.

    Attributes
    ----------
    start_s : float
        Starting time of the window, in seconds.
    stop_s : float
        Ending time of the window, in seconds.
    statistics : PowerStatistics
        Statistics calculated using only this window's samples.
    """

    start_s: float
    stop_s: float
    statistics: PowerStatistics


@dataclass(frozen=True)
class PowerSpectrum:
    """One-sided power spectral density of mean-subtracted optical power.

    Attributes
    ----------
    frequency_hz : FloatArray
        Nonnegative FFT frequencies, in hertz.
    psd_w2_per_hz : FloatArray
        One-sided power spectral density, in watts squared per hertz.
    """

    frequency_hz: FloatArray
    psd_w2_per_hz: FloatArray


def _numeric_rows(path: Path) -> list[list[float]]:
    """Collect rows of numeric fields from a text or CSV file.

    Parameters
    ----------
    path : Path
        File with whitespace-, comma-, tab-, or semicolon-separated fields.

    Returns
    -------
    list[list[float]]
        Consistently shaped numeric rows; text headers are ignored.

    Notes
    -----
    This permissive parser targets power-meter exports. For files containing
    dates or metadata, only tokens that parse as full floating-point numbers
    are retained. The most common numeric column count is used to discard
    occasional metadata rows. Review your file's first lines if the result
    looks suspicious, especially when the export contains multiple channels.
    """
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8-sig", errors="replace") as stream:
        for original in stream:
            line = original.strip()
            if not line or line.startswith(("#", "%", "//")):
                continue
            tokens = re.split(r"[,;\t ]+", line)
            values: list[float] = []
            for token in tokens:
                try:
                    value = float(token)
                except ValueError:
                    continue
                if np.isfinite(value):
                    values.append(value)
            if values:
                rows.append(values)

    if not rows:
        raise ValueError(f"No numeric measurements found in {path}.")

    counts: dict[int, int] = {}
    for row in rows:
        counts[len(row)] = counts.get(len(row), 0) + 1
    common_width = max(counts, key=lambda width: counts[width])
    return [row for row in rows if len(row) == common_width]


def convert_to_watts(values: FloatArray, unit: str) -> FloatArray:
    """Convert optical-power measurements into linear watts.

    Parameters
    ----------
    values : FloatArray
        Measured power values.
    unit : str
        One of ``dbm``, ``w``, ``mw``, ``uw``, or ``nw``.

    Returns
    -------
    FloatArray
        Power in watts, with the same shape as ``values``.

    Raises
    ------
    ValueError
        If the unit is unsupported or linear power contains negatives.
    """
    normalized = unit.lower()
    scales = {"w": 1.0, "mw": 1e-3, "uw": 1e-6, "nw": 1e-9}
    if normalized == "dbm":
        result = np.asarray(
            1e-3 * np.power(10.0, values / 10.0), dtype=np.float64
        )
    elif normalized in scales:
        result = np.asarray(values * scales[normalized], dtype=np.float64)
    else:
        raise ValueError(
            f"Unknown unit '{unit}'. Choose dbm, w, mw, uw, or nw."
        )
    if not np.all(np.isfinite(result)) or np.any(result < 0.0):
        raise ValueError("Converted power must be finite and nonnegative.")
    return result


def load_power_file(
    path: Path,
    sample_rate_hz: float = 100.0,
    unit: str = "dbm",
    power_column: int = -1,
    label: str | None = None,
    time_column: int | None = None,
) -> PowerSeries:
    """Load a power-meter text file as a uniformly sampled power series.

    Parameters
    ----------
    path : Path
        Input text or CSV file. Both one-column and multi-column files work.
    sample_rate_hz : float, optional
        Sampling frequency. LaiQa reports 100 Hz.
    unit : str, optional
        Unit used *in the source file*, not necessarily the plotted unit.
        The default ``dbm`` is a configurable assumption; verify your file.
    power_column : int, optional
        Zero-based numeric column; ``-1`` selects the last numeric column.
    label : str or None, optional
        Label used for reports and figures.
    time_column : int or None, optional
        Numeric timestamp column in seconds; None uses uniform times.

    Returns
    -------
    PowerSeries
        Uniform sampling times and linear optical power.

    Notes
    -----
    When timestamps are provided, linear interpolation creates a common
    grid for spectral and equal-duration analyses. Original values are
    retained for raw statistics. Interpolation can attenuate high-frequency
    power and does not recover missing information.
    """
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0.0:
        raise ValueError("Sample rate must be positive.")
    if not path.is_file():
        raise FileNotFoundError(f"Missing measurement file: {path}")
    rows = _numeric_rows(path)
    try:
        raw = np.asarray([row[power_column] for row in rows], dtype=np.float64)
    except IndexError as exc:
        raise ValueError("Requested power column does not exist.") from exc
    power_w = convert_to_watts(raw, unit)
    if len(power_w) < 2:
        raise ValueError("At least two optical-power samples are required.")
    if time_column is not None:
        try:
            raw_time = np.asarray(
                [row[time_column] for row in rows], dtype=np.float64
            )
        except IndexError as exc:
            raise ValueError("Requested time column does not exist.") from exc
        if np.any(np.diff(raw_time) <= 0):
            raise ValueError("Timestamps must be strictly increasing.")
        raw_time = raw_time - raw_time[0]
        duration = float(raw_time[-1])
        count = int(np.floor(duration * sample_rate_hz)) + 1
        time_s = np.arange(count, dtype=np.float64) / sample_rate_hz
        interpolated = np.interp(time_s, raw_time, power_w)
        return PowerSeries(time_s, interpolated, sample_rate_hz,
                           label or path.stem, raw_time, power_w)
    time_s = np.arange(len(power_w), dtype=np.float64) / sample_rate_hz
    return PowerSeries(time_s, power_w, sample_rate_hz, label or path.stem)


def calculate_statistics(power_w: FloatArray) -> PowerStatistics:
    """Calculate optical-power fluctuations and their scintillation index.

    Parameters
    ----------
    power_w : FloatArray
        Finite nonnegative optical-power samples in linear watts.

    Returns
    -------
    PowerStatistics
        Population mean, variance, standard deviation, and normalized variance.

    Notes
    -----
    The scintillation index is Var(P) / E[P]**2, equivalent to
    E[P**2]/E[P]**2 - 1. Use linear power, *not* logarithmic dBm values.
    """
    data = np.asarray(power_w, dtype=np.float64)
    if data.size == 0 or not np.all(np.isfinite(data)) or np.any(data < 0):
        raise ValueError("Expected finite, nonnegative, nonempty power.")
    mean = float(np.mean(data))
    if mean <= 0.0:
        raise ValueError("Cannot normalize fluctuations with zero mean power.")
    variance = float(np.var(data, ddof=0))
    return PowerStatistics(
        mean_w=mean,
        std_w=float(np.sqrt(variance)),
        variance_w2=variance,
        scintillation_index=variance / mean**2,
        count=int(data.size),
    )


def split_into_windows(
    series: PowerSeries, window_seconds: float = 50.0
) -> list[PowerWindow]:
    """Analyze consecutive, non-overlapping windows of optical-power samples.

    Parameters
    ----------
    series : PowerSeries
        Uniformly sampled power measurement.
    window_seconds : float, optional
        Window duration. The LaiQa README uses 50 seconds.

    Returns
    -------
    list[PowerWindow]
        Statistical summaries for complete windows only.

    Notes
    -----
    A trailing incomplete window is omitted to keep day/night summaries
    comparable. If the file is shorter than one window, an error is raised.
    """
    if not np.isfinite(window_seconds) or window_seconds <= 0.0:
        raise ValueError("Window duration must be positive.")
    window_size = int(round(window_seconds * series.sample_rate_hz))
    if window_size < 2:
        raise ValueError("Each window needs at least two samples.")
    count = len(series.power_w) // window_size
    if count == 0:
        raise ValueError("Recording is shorter than one analysis window.")
    windows: list[PowerWindow] = []
    for index in range(count):
        first = index * window_size
        last = first + window_size
        stats = calculate_statistics(series.power_w[first:last])
        windows.append(
            PowerWindow(
                start_s=first / series.sample_rate_hz,
                stop_s=last / series.sample_rate_hz,
                statistics=stats,
            )
        )
    return windows


def compute_power_spectrum(series: PowerSeries) -> PowerSpectrum:
    """Compute a one-sided FFT power spectral density (PSD).

    Parameters
    ----------
    series : PowerSeries
        Uniformly sampled power measurements in watts.

    Returns
    -------
    PowerSpectrum
        Frequencies and one-sided PSD estimates.

    Notes
    -----
    Subtracting the mean removes the DC component. A Hann window reduces
    leakage. The PSD is normalized by the window energy, the sample rate,
    and the one-sided frequency-bin correction. Frequencies are limited to
    the Nyquist frequency (half the sample rate).
    """
    signal = series.power_w - np.mean(series.power_w)
    count = len(signal)
    if count < 3:
        raise ValueError("Hann-window FFT requires at least three samples.")
    window = np.hanning(count)
    window_energy = float(np.sum(window**2))
    if window_energy <= 0.0:
        raise ValueError("FFT window normalization failed.")
    fft_values = np.fft.rfft(signal * window)
    psd = np.abs(fft_values) ** 2 / (series.sample_rate_hz * window_energy)
    if count % 2 == 0:
        psd[1:-1] *= 2.0
    else:
        psd[1:] *= 2.0
    frequency = np.fft.rfftfreq(count, d=1.0 / series.sample_rate_hz)
    return PowerSpectrum(
        np.asarray(frequency, dtype=np.float64),
        np.asarray(psd, dtype=np.float64),
    )


def watts_to_dbm(power_w: FloatArray) -> FloatArray:
    """Convert positive power in watts to dBm for visualization.

    Parameters
    ----------
    power_w : FloatArray
        Received optical power in watts.

    Returns
    -------
    FloatArray
        Optical power in decibels relative to one milliwatt.
    """
    positive = np.maximum(np.asarray(power_w, dtype=np.float64), 1e-300)
    return np.asarray(10.0 * np.log10(positive / 1e-3), dtype=np.float64)


@dataclass(frozen=True)
class RobustStatistics:
    """Robust power statistics and an outlier sensitivity calculation.

    Attributes
    ----------
    minimum_w, q1_w, median_w, q3_w, maximum_w : float
        Minimum, quartiles and maximum of the complete linear power data.
    lower_w, upper_w : float
        Tukey fences in watts.
    flagged_count : int
        Number of samples outside the fences.
    flagged_percent : float
        Percentage of the complete dataset flagged.
    retained_count : int
        Number of samples within the fences.
    retained_scintillation : float
        Sensitivity-only scintillation index of retained samples.
    """

    minimum_w: float
    q1_w: float
    median_w: float
    q3_w: float
    maximum_w: float
    lower_w: float
    upper_w: float
    flagged_count: int
    flagged_percent: float
    retained_count: int
    retained_scintillation: float


def outlier_mask(power_w: FloatArray) -> NDArray[np.bool_]:
    """Flag potential outliers using 1.5 times the linear-power IQR.

    Parameters
    ----------
    power_w : FloatArray
        Nonnegative finite optical power in watts.

    Returns
    -------
    NDArray[np.bool_]
        True for samples strictly outside the Tukey fences.

    Notes
    -----
    Flags are not evidence of measurement error. No sample is removed from
    primary analysis. A zero IQR is allowed.
    """
    calculate_statistics(power_w)
    q1, q3 = np.percentile(power_w, [25, 75])
    spread = q3 - q1
    return np.asarray(
        (power_w < q1 - 1.5 * spread) | (power_w > q3 + 1.5 * spread),
        dtype=np.bool_,
    )


def robust_statistics(power_w: FloatArray) -> RobustStatistics:
    """Calculate quantiles and sensitivity to potential outliers.

    Parameters
    ----------
    power_w : FloatArray
        Received power in linear watts.

    Returns
    -------
    RobustStatistics
        Quantiles, IQR fences, flag rate and retained-sample scintillation.
        The latter is NaN when no positive retained mean exists.
    """
    mask = outlier_mask(power_w)
    q1, median, q3 = np.percentile(power_w, [25, 50, 75])
    spread = q3 - q1
    kept = power_w[~mask]
    filtered = float("nan")
    if kept.size and float(np.mean(kept)) > 0:
        filtered = calculate_statistics(kept).scintillation_index
    flagged = int(np.count_nonzero(mask))
    return RobustStatistics(
        float(np.min(power_w)), float(q1), float(median), float(q3),
        float(np.max(power_w)), float(q1 - 1.5 * spread),
        float(q3 + 1.5 * spread), flagged,
        100.0 * flagged / power_w.size, int(kept.size), filtered,
    )


def match_recordings(
    recordings: list[PowerSeries], window_seconds: float = 50.0,
) -> list[PowerSeries]:
    """Select equal-length leading complete windows from each recording.

    Parameters
    ----------
    recordings : list[PowerSeries]
        Uniformly sampled recordings with identical sample rates.
    window_seconds : float, optional
        Duration of each non-overlapping window.

    Returns
    -------
    list[PowerSeries]
        Equal-length views; the original recordings remain unchanged.
    """
    if not recordings:
        raise ValueError("At least one recording is required.")
    rate = recordings[0].sample_rate_hz
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Sample rate must be finite and positive.")
    if any(item.sample_rate_hz != rate for item in recordings):
        raise ValueError("Matched recordings need identical sample rates.")
    if not np.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("Window duration must be finite and positive.")
    size = int(round(rate * window_seconds))
    if size < 3:
        raise ValueError("Comparison windows require at least three samples.")
    count = min(len(item.power_w) for item in recordings) // size * size
    if count == 0:
        raise ValueError("Each recording must contain one complete window.")
    return [
        PowerSeries(item.time_s[:count], item.power_w[:count], rate,
                    item.label)
        for item in recordings
    ]


def compute_welch_spectrum(
    series: PowerSeries, window_seconds: float = 50.0,
) -> PowerSpectrum:
    """Estimate one-sided PSD by averaging overlapping Hann-window FFTs.

    Parameters
    ----------
    series : PowerSeries
        Uniform optical-power measurements in watts.
    window_seconds : float, optional
        Segment duration; default 50 seconds gives 0.02 Hz at 100 Hz.

    Returns
    -------
    PowerSpectrum
        Frequencies and unnormalized PSD in watts squared per hertz.

    Notes
    -----
    Uses 50 percent overlap, per-segment mean removal, density scaling and
    an arithmetic mean of periodograms. Normalization by mean power squared
    occurs in the reporting layer.
    """
    if not np.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("Window duration must be finite and positive.")
    if not np.isfinite(series.sample_rate_hz) or series.sample_rate_hz <= 0:
        raise ValueError("Sample rate must be finite and positive.")
    size = int(round(window_seconds * series.sample_rate_hz))
    if size < 3 or size > len(series.power_w):
        raise ValueError("Welch segment must fit and have at least 3 samples.")
    frequency, density = welch(
        series.power_w, fs=series.sample_rate_hz, window="hann",
        nperseg=size, noverlap=size // 2, detrend="constant",
        return_onesided=True, scaling="density", average="mean",
    )
    return PowerSpectrum(
        np.asarray(frequency, dtype=np.float64),
        np.asarray(density, dtype=np.float64),
    )
