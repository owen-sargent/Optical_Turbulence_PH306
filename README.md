# PH 306 Final Project: Optical Turbulence

## Overview

Analyze received optical power from a 500 m free-space optical link, comparing
day and night scintillation, frequency spectra, and power distributions.
A separate image/video pipeline measures laser-spot position, RMS spot width
and beam wander for future PH 499 work. These are observational analysis
methods, not a numerical propagation simulation.

## Installation and Running

Use Python 3.14 (standard CPython), from the repository root:

```powershell
python -m pip install -r requirements.txt
python project.py
python -m pytest -q
python -m flake8 .
python -m mypy project.py
```

The default entry point needs no input or arguments. It prints quantitative
verification and creates figures and CSVs. Place both extracted experimental
files, Day_500m.txt and Night_500m.txt, beside project.py. Download the two
original archives from the Zenodo record in Sources. Both supplied files have
the header Time(s), Power (mW). The default uses
mW in column 1 and timestamps in column 0. Change the constants in project.py
for other exports. If neither file is present, the default executes a
fixed-seed synthetic demonstration; every figure is marked synthetic and
saved separately in output/demo. If just one file is present, the program
raises an error to prevent a misleading comparison.

Optional commands (the original CLI is retained):

```powershell
python main.py power --unit mw --power-column 1 --time-column 0 --sample-rate 50
python main.py power --unit w --power-column 1 --time-column 0
python main.py demo
python main.py images --input images --channel red-excess --fps 240
python main.py video --input laser_recording.mp4 --channel red-excess --stride 5
```

Add --background blank_paper.png for a reference image. Use --threshold
to adjust segmentation. Use the original acquisition rate for images;
video timestamps reflect playback FPS, which may differ in slow-motion
exports.

## Parameters and Assumptions

- LaiQa: 1550 nm laser, 500 m path, nominal 100 Hz optical-power sampling.
  The Zenodo metadata lists a 25-minute night and 12-minute daylight session;
  actual supplied files contain 64,435 daytime and 102,939 nighttime samples,
  spanning 700.052304 and 1450.410704 seconds respectively.
- The permissive loader accepts whitespace, comma, tab or semicolon fields,
  selects the most common numeric row width, and optionally uses timestamps.
  The supplied files have strictly increasing, irregular sample times (mean
  rates approximately 92 and 71 Hz). Real runs linearly interpolate onto a
  common 50 Hz grid for time comparisons and FFT/Welch; original measurements
  remain available for raw statistics and the full trace. The 25 Hz grid
  Nyquist limit is not a guarantee of reliable spectral content to 25 Hz:
  irregular sampling and interpolation attenuate and distort high frequencies.
  The grid is not an anti-aliasing filter. Interpret the spectra descriptively,
  especially near the upper limit.
- Convert dBm to watts: P(W) = 0.001 * 10**(P(dBm)/10).
  For the supplied mW data use P(W) = 0.001 * P(mW).
  SI = population variance(P) / mean(P)**2. Use linear watts, never dBm.
- All complete recordings are retained for primary statistics and full
  time-series plots. Equal-duration comparisons use the first common number
  of complete, non-overlapping 50-second windows (2500 samples at 50 Hz; demo uses 100 Hz).
  Trailing incomplete windows are excluded only from window statistics.
  Matched elapsed times are not simultaneous observations and do not remove
  meteorological differences or possible nonstationarity.
- Potential sample outliers are flagged in linear watts using 1.5 IQR Tukey
  fences; they are not assumed erroneous or removed from primary results.
  The filtered SI is only a sensitivity analysis. If retained mean is zero,
  filtered SI is reported as NaN. Counts and rates are exported.
- Full-record Hann-window FFT remains available in the spectral CSV.
  Matched Welch spectra average 50-second Hann periodograms with 50% overlap
  and per-segment mean removal. Matched spectra use the same 0.02 Hz frequency grid, and normalize PSD by mean power squared. Equal durations
  give equal segment counts; real-data Nyquist is 25 Hz and the 0.02 Hz
  frequency spacing is unchanged. Window averages are not independent estimates
  when overlapping.
- Shared-bin histograms use full sample counts in the density denominator;
  central percentile display limits omit only plotted tails, with the
  omitted percentage shown. The empirical CDF includes all matched samples.
  Time plots use min/max envelopes for long records, preserving short spikes;
  flagged markers may be display-sampled, never removed from statistics.
- Camera color-excess segmentation subtracts a reference or a 40th percentile
  background estimate, selects the strongest connected region, and computes
  intensity-weighted centroid and RMS widths. RMS beam wander is
  sqrt(var(x_centroid) + var(y_centroid)) over detected frames. Widths and
  wander are pixels; integrated brightness is uncalibrated camera counts.
  Thresholding truncates the spot and can bias width/brightness.
- Optical power can fluctuate due to turbulence, alignment and mechanical
  motion. Spectral peaks do not uniquely identify a physical cause. No
  refractive-index structure parameter or causal inference is claimed.
- The synthetic example has artificial fluctuations and unequal lengths;
  it demonstrates functionality, not atmospheric measurements or a validated
  atmospheric model.

## Validation

project.py runs validation.run_validation() and prints expected and computed
values, absolute errors, tolerances and pass/fail. Verification includes
constant-power SI = 0; sinusoidal power P(t)=P0(1+A sin(2 pi f t)), whose
analytical SI = A**2/2 = 0.02 for A=0.2; a known 7 Hz FFT and Welch peak;
and recovery of a known synthetic laser centroid (64,39) px. Results are
saved to output/validation/verification.csv. Failed checks raise an error.
Regression tests cover conversions, statistics, windows, FFT, Welch,
unequal lengths, outliers, image detection and file parsing.

## Outputs

Real power results: output/power/; synthetic results: output/demo/power/.
Figures are saved at 300 DPI with a consistent daytime/nighttime palette.

| Figure | Interpretation |
| --- | --- |
| 01_power_vs_time.png | Full power traces with common scales, IQR flags and matched-duration boundary |
| 02_matched_power.png | Equal-duration mean-normalized fluctuations |
| 03_welch_spectra.png | Matched, averaged, normalized frequency spectra |
| 04_normalized_distribution.png | Shared-bin density and complete empirical CDF |
| 05_scintillation_by_window.png | SI evolution over complete windows |
| 06_scintillation_comparison.png | Full and matched window box plots |
| 07_outlier_sensitivity.png | Primary and flagged-sample-excluded SI |

raw_power_summary.csv reports original sample counts, timestamp spacing,
mean rate, raw sample-based SI and outlier sensitivity. Raw sample-based SI
weights samples equally; grid-based SI approximates equal-time weighting but
is affected by interpolation. power_summary.csv reports full/matched grid durations, samples, mean, variance,
SI, quantiles, IQR fences, flag rates and sensitivity. power_windows.csv
reports window statistics and membership in the matched comparison.
power_spectra.csv reports original FFT and matched Welch spectra.

Camera reports contain the spot diagnostic, centroid trajectory, position
and width time series, relative brightness, beam_tracking.csv and
beam_summary.csv. Default demo camera results are in output/demo/images/.
Optional real camera results are in output/images/ or output/video/.

For CodeGrade, execute the default program locally and include the generated
output figures and verification CSV with the source package. Do not submit
synthetic plots as experimental findings. The repository does not bundle
the raw external archives. Include the extracted data files in a CodeGrade
project upload if experimental analysis must run there.

## Sources

- Kourelias et al. (2025), DS3 Intra-campus and Inter-campus FSO links
  characterization campaign for polarization-encoded QKD, Zenodo.
  DOI: https://doi.org/10.5281/zenodo.15776230 (CC BY 4.0).
- SciPy Welch PSD documentation:
  https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html
- NumPy FFT documentation: https://numpy.org/doc/stable/reference/routines.fft.html
- Existing project implementation and course PH 306 numerical methods.
