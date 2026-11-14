"""Import and analyze optical-power measurements from a free-space laser link.

This module has no plotting or command-line dependencies so its calculations can
be reused later with camera-derived intensity measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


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
    """

    time_s: FloatArray
    power_w: FloatArray
    sample_rate_hz: float
    label: str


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
        result = np.asarray(1e-3 * np.power(10.0, values / 10.0), dtype=np.float64)
    elif normalized in scales:
        result = np.asarray(values * scales[normalized], dtype=np.float64)
    else:
        raise ValueError(f"Unknown unit '{unit}'. Choose dbm, w, mw, uw, or nw.")
    if not np.all(np.isfinite(result)) or np.any(result < 0.0):
        raise ValueError("Converted optical power must be finite and nonnegative.")
    return result


def load_power_file(
    path: Path,
    sample_rate_hz: float = 100.0,
    unit: str = "dbm",
    power_column: int = -1,
    label: str | None = None,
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

    Returns
    -------
    PowerSeries
        Uniform sampling times and linear optical power.

    Notes
    -----
    Time stamps in the source file are not used. The time axis is constructed
    from the supplied sampling frequency. Reconcile dropped samples or
    irregular time stamps before treating the data as uniformly sampled.
    """
    if sample_rate_hz <= 0.0:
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
        raise ValueError("Expected nonempty, finite, nonnegative power in watts.")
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
    if window_seconds <= 0.0:
        raise ValueError("Window duration must be positive.")
    window_size = int(round(window_seconds * series.sample_rate_hz))
    if window_size < 2:
        raise ValueError("Each window needs at least two samples.")
    count = len(series.power_w) // window_size
    if count == 0:
        raise ValueError("Recording is shorter than one complete analysis window.")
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
    if count < 2:
        raise ValueError("FFT requires at least two samples.")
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
