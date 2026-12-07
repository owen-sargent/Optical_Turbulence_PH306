# PH 306 Final Project: Optical Turbulence

## Overview

Analyze received optical power from a 500 m free-space optical link, comparing
day and night scintillation, frequency spectra, and power distributions.
A separate image/video pipeline measures laser-spot position, RMS spot width
and beam wander for future PH 499 work. These are observational analysis
methods, not a numerical propagation simulation.

**Main experimental finding:** the matched 700-second daytime recording has
approximately 15 times the nighttime relative power variance. This difference
persists when examining the original samples and excluding potential outliers
for sensitivity analysis. The measurements demonstrate stronger daytime
relative power fluctuations in these sessions, but do not establish that
atmospheric turbulence alone caused the difference.


### Computational workflow

```text
Day_500m.txt + Night_500m.txt
             |
             v
Read recorded timestamps; convert mW to W
             |
      +------+-----------------------+
      |                              |
      v                              v
Original measurements        Common uniform 50 Hz grid
      |                              |
      v                              +----------------------+
Raw statistics and IQR flags         |                      |
      |                              v                      v
      |                        Matched windows       FFT / Welch PSD
      |                              |                      |
      +------------------------------+----------------------+
                                     |
                                     v
                             Nine figures + CSVs
```

A separate fixed-seed numerical verification runs before the default
experimental or synthetic analysis. Camera tracking is a separate workflow.

### Repository organization

| File | Purpose |
| --- | --- |
| [project.py](project.py) | Default entry point; parameters, verification, workflow selection |
| [main.py](main.py) | Analysis orchestration and optional command-line interface |
| [power_analysis.py](power_analysis.py) | Power units, timestamps, interpolation, statistics, IQR, FFT and Welch |
| [image_processing.py](image_processing.py) | Image/video segmentation, weighted centroid and RMS widths |
| [plotting.py](plotting.py) | Object-oriented Matplotlib figures and CSV reports |
| [validation.py](validation.py) | Quantitative checks with known analytical values |
| [numerical_studies.py](numerical_studies.py) | Exact piecewise-linear reference, grid convergence and window sensitivity |
| [study_reporting.py](study_reporting.py) | Two numerical-study figures and CSV exports |
| [demo_data.py](demo_data.py) | Reproducible synthetic power and camera inputs |
| [tests/test_analysis.py](tests/test_analysis.py) | Regression tests |
| [requirements.txt](requirements.txt) | Version-bounded dependencies |
| [mypy.ini](mypy.ini) | Static type-checking configuration |

## Installation and Running

Use Python 3.14 (standard CPython), from the repository root. A virtual
environment is recommended; activate it before installing requirements.
For Windows Git Bash, for example:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

On Linux/macOS use `source .venv/bin/activate` instead. In Windows
PowerShell use `.\.venv\Scripts\Activate.ps1`.

Install and check the project with the same Python interpreter:

```powershell
python --version
python -m pip install -r requirements.txt
python -m pip check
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

### Expected behavior of each run

| Command or input condition | What to expect | Destination |
| --- | --- | --- |
| `python project.py`, both files present | Six verification checks, then real optical-power analysis with nine figures and six power CSVs | `output/validation/`, `output/power/` |
| `python project.py`, neither file present | Six checks, synthetic unequal-length power data and synthetic camera frames, labeled demo figures | `output/validation/`, `output/demo/` |
| `python project.py`, only one file present | Explicit error after verification; supply both files | Verification CSV may already exist |
| `python main.py power` | Real-data power analysis using CLI parameters | `output/power/` by default |
| `python main.py demo` | Synthetic power and image analysis | `demo_run/` by default |
| `python main.py images ...` | Track a spot in saved still images | `output/images/` by default |
| `python main.py video ...` | Track a spot in sampled video frames | `output/video/` by default |

The real-data default does not automatically process camera images. It prints
original sample counts, elapsed time, mean sample rates, matched duration,
scintillation indices, complete window counts, trailing samples and flag
percentages. No user input, display window or live camera is required.
The output directories are created automatically. The program does not need
network access after installing packages and downloading the data.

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

### Troubleshooting and reproducibility

| Symptom | Action |
| --- | --- |
| Missing NumPy or another dependency | Run `python -m pip install -r requirements.txt` and `python -m pip check` with the interpreter that runs the project. |
| CodeGrade cannot import a package | Check the dependency installation log and whether the grader uses the same environment. Importing project.py alone does not execute the analysis. |
| Unexpected synthetic outputs | Confirm both original TXT files are in the current working directory, not just in an archive or another folder. |
| Incorrect power scale | Inspect the file header and confirm POWER_UNIT and POWER_COLUMN. The supplied files are mW, not dBm. |
| Invalid timestamps | Inspect the timestamp column and confirm it is in seconds and strictly increasing. |
| Recording shorter than a complete window | Choose a shorter window that fits both recordings. |
| Numerical verification fails | Read the printed expected values, computed values, errors and tolerances; investigate before using the results. |
| No spot detected in camera data | Check the color channel, threshold, exposure, and matching background image. |
| Old figures remain in output folders | Archive or remove obsolete outputs before rerunning; the program does not automatically remove unrelated files. |

For a reproducibility record, retain the exact input files, project commit,
Python version, package versions (`python -m pip freeze`), parameter settings,
and output CSVs. The synthetic inputs use a fixed random seed. The real-data
outputs are deterministic for the same input and numerical environment, up to
ordinary floating-point differences.

## Parameters and Assumptions


### Parameter reference

Edit the constants near the top of `project.py` to change the no-argument
experimental run. For exploratory runs, use `main.py power` with the
corresponding flags instead, leaving the reproducible default unchanged.

| Parameter in project.py | CLI equivalent | Default | Effect |
| --- | --- | --- | --- |
| SAMPLE_RATE_HZ | --sample-rate | 50 Hz | Common interpolation rate; determines grid spacing and grid Nyquist frequency. Increasing it cannot recover missing observations. |
| WINDOW_SECONDS | --window-seconds | 50 s | Statistical window and Welch segment length. Longer windows give finer frequency bins but fewer complete windows. |
| POWER_UNIT | --unit | mw | Input unit; supported units are dbm, w, mw, uw, nw. Converted internally to watts. |
| POWER_COLUMN | --power-column | 1 | Zero-based numeric column containing measured power. |
| TIME_COLUMN | --time-column | 0 | Zero-based numeric timestamp column in seconds. |
| Input filenames | --day / --night | Day_500m.txt / Night_500m.txt | Select the two recordings. The CLI accepts alternative paths. |
| Output folder | --output | output/power | Choose a separate output folder for parameter studies. |

For example, compare 25-second windows with the original 50-second default:

```bash
python main.py power --window-seconds 25 --output output/window_25s
```

At 50 Hz, the default window contains 2,500 grid samples and the 25-second
alternative contains 1,250. Frequency-bin spacing changes from 0.02 Hz
to 0.04 Hz. Both analyses use the same original input recordings.

| Camera/demo parameter | Default | How to change / effect |
| --- | --- | --- |
| Color channel | red-excess | --channel selects luminance, a single RGB channel or color excess |
| Segmentation threshold | 0.25 | --threshold sets a fraction of the peak signal; larger values restrict the detected region |
| Image frame rate | 1 FPS | --fps sets image sequence time spacing; use the actual acquisition rate |
| Video stride | 5 | --stride samples every fifth original frame by default |
| Maximum video frames | 500 | --max-frames limits processed frames; 0 permits all sampled frames |
| Background | None | --background supplies a matching laser-off reference image |
| Synthetic random seed | 2026 | Fixed in demo_data.py; retain for reproducibility |
| Synthetic sample rate | 100 Hz | Fixed in demo_data.py and the demo orchestration; distinct from the real 50 Hz interpolation grid |

### Physical and numerical assumptions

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

### Verified reference results

The committed [verification CSV](output/validation/verification.csv) contains
these six successful checks from the project run. Values below are rounded
for readability; the CSV retains the computed precision.

| Check | Expected | Computed (rounded) | Absolute error | Tolerance | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Constant-power SI | 0 | 0 | 0 | 1e-12 | Success |
| Sinusoidal SI | 0.02 | 0.02 | 1.04e-17 | 1e-12 | Success |
| FFT peak (Hz) | 7 | 7 | 0 | 0.02 | Success |
| Welch peak (Hz) | 7 | 7 | 0 | 0.02 | Success |
| Centroid x (px) | 64 | 64 | 1.42e-14 | 0.15 | Success |
| Centroid y (px) | 39 | 39 | 0 | 0.15 | Success |

For the sinusoidal check, averaging over complete periods gives mean P0
and variance P0^2 A^2 / 2, so SI = A^2 / 2. With A = 0.2 this is 0.02.
The frequency checks verify the recovered peak against a known injected
7 Hz signal. The camera checks use a synthetic spot at known coordinates.
These checks validate the numerical routines, not an atmospheric model.


### Independent numerical studies

The default power analysis also runs two parameter studies without changing
the original seven figures, six verification checks or default parameters.
Both studies use original observations or the existing uniform grid as
appropriate. The new figures and CSVs are written alongside the power outputs.

#### Figure 8 — Interpolation convergence

For a piecewise-linear power curve with consecutive endpoints a and b and
time interval dt, the integral of power is dt(a+b)/2. The integral of
the square of a linear segment is dt(a^2+ab+b^2)/3. The implementation
integrates the mean, then applies the second formula to mean-centered
endpoints to obtain the time-weighted variance without cancellation.

The reference SI is the time-weighted variance divided by the squared
time-weighted mean. It is exact for the chosen linear interpolant, **not**
for the unknown atmospheric signal between measured timestamps. The
grid-based SI is compared against that independent integration on the same
leading physical interval. Integer-second truncation avoids comparing
unequal time ranges. Rates 25, 50, 100, 200 and 400 Hz are evaluated, plus
the selected primary rate if different. Higher rates refine numerical
integration; they do not increase physical measurement bandwidth.

Reference values independently calculated from the supplied raw files
over the common 700-second interval (rounded):

| Grid rate (Hz) | Day SI | Day relative error (%) | Night SI | Night relative error (%) |
| ---: | ---: | ---: | ---: | ---: |
| 25 | 0.06491560 | 1.0275 | 0.00430840 | 1.0115 |
| 50 | 0.06544278 | 0.2238 | 0.00435634 | 0.09008 |
| 100 | 0.06557468 | 0.02268 | 0.00435262 | 0.004517 |
| 200 | 0.06558245 | 0.01085 | 0.00435255 | 0.002937 |
| 400 | 0.06558726 | 0.003511 | 0.00435250 | 0.001756 |

Exact linear-interpolant references: day 0.06558955955; night
0.00435242122. At the chosen 50 Hz rate, both integration errors are below
0.25% for these recordings. This supports the numerical resolution of the
reported SI comparison but does not validate high-frequency spectral
content or eliminate errors caused by the choice of interpolant.

The program creates `08_interpolation_convergence.png` and
`interpolation_convergence.csv`. The figure shows estimates and reference
lines, plus relative errors. The CSV includes the interval, rate, sample
count, reference, computed SI, absolute error and relative error percent.
Relative error is undefined (NaN) for a zero reference; absolute error
remains available.

#### Figure 9 — Window-duration sensitivity

At the original 50 Hz grid, use 25, 50 and 100-second non-overlapping
windows. Prefer a common leading duration divisible by all usable window
sizes. For the supplied recordings this is 700 seconds for every choice.
For shorter or unusually sampled recordings, sizes that do not fit are
skipped and actual matched durations are reported; if a common complete
interval is impossible, each size uses its own matched subset.

Reference results independently calculated from the supplied files
(rounded); these are means and medians of individual window SI values,
not SI of the combined full record:

| Window (s) | Windows each | Day mean SI | Night mean SI | Day median SI | Night median SI | Mean ratio | Median ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 28 | 0.059696 | 0.004096 | 0.041233 | 0.003795 | 14.58 | 10.86 |
| 50 | 14 | 0.059989 | 0.004160 | 0.046675 | 0.004043 | 14.42 | 11.55 |
| 100 | 7 | 0.060728 | 0.004237 | 0.055876 | 0.004244 | 14.33 | 13.17 |

The daytime mean window SI remains substantially larger across all three
choices, and the median comparison reaches the same qualitative conclusion.
Changing window length trades temporal resolution and sample count against
statistical stability. The corresponding Welch bin widths would be 0.04,
0.02 and 0.01 Hz, respectively, at these segment lengths; this study does
not recompute the spectra. It is a parameter sensitivity analysis, not
a numerical convergence test or an estimate of statistical significance.

The program creates `09_window_sensitivity.png` and
`window_sensitivity.csv`. The figure shows paired means and medians and
their ratios; the CSV records actual grid rate, requested and effective
window duration, matched duration, number of windows and paired SI
statistics. A ratio with zero denominator is undefined (NaN).

Regression tests cover the analytical ramp SI of 1/12 with nonuniform
timestamps, constant power, invalid timestamps, refinement error,
matched-duration window ratios and short-recording handling.

## Outputs

Real power results: output/power/; synthetic results: output/demo/power/.
Figures are saved at 300 DPI with a consistent daytime/nighttime palette.


### Reproducing the experimental results

The values below come from the committed
[raw summary](output/power/raw_power_summary.csv),
[grid summary](output/power/power_summary.csv), and
[window statistics](output/power/power_windows.csv).
They are reference values for the supplied two TXT files and default settings.

| Quantity | Daytime | Nighttime |
| --- | ---: | ---: |
| Original samples | 64,435 | 102,939 |
| Actual elapsed duration (s) | 700.052304 | 1450.410704 |
| Mean original sampling rate (Hz) | 92.0417 | 70.9716 |
| Raw mean received power (µW) | 1.959481 | 9.341895 |
| Raw sample-based SI | 0.069822 | 0.004486 |
| Full-grid SI | 0.065492 | 0.004124 |
| Matched-grid SI | 0.065443 | 0.004356 |
| Matched duration (s) | 700 | 700 |
| Matched grid samples | 35,000 | 35,000 |
| Complete full-record windows | 14 | 29 |
| Matched windows | 14 | 14 |
| Trailing grid samples | 3 | 21 |
| Raw IQR-flagged samples | 700 | 1,330 |
| Raw flag percentage | 1.086% | 1.292% |
| Raw SI excluding flagged samples | 0.063820 | 0.004013 |

The raw daytime/nighttime SI ratio is approximately 15.56. The matched-grid
ratio is approximately 15.02; the raw sensitivity-only ratio is approximately
15.90. These three analyses support the same qualitative finding. SI is
dimensionless and represents relative variance, not relative standard
deviation; the matched coefficient-of-variation ratio is approximately
sqrt(15.02) = 3.88. The nighttime mean received power is about 4.77 times
the daytime mean, so absolute power and relative fluctuations must be
interpreted separately.

### Experimental figure guide

The seven figures below are the current committed experimental outputs.
The numbers identify the output sequence and can be used as a reference
when mapping plots into the final report or presentation. Final report
figure numbers may differ. Orange denotes daytime and blue denotes nighttime
in the main comparison plots; the sensitivity bars distinguish analysis
methods. Each PNG can be opened independently at full resolution.

#### Figure 1 — Received optical power

![Figure 1 — Received optical power](output/power/01_power_vs_time.png)

Uses recorded elapsed time and dBm for the full original traces. The common axes expose the longer nighttime recording, the different absolute power levels, and flagged potential outliers. A dashed boundary marks the matched 700-second duration. This supports the data description and explains why a matched comparison is needed.

[Open PNG](output/power/01_power_vs_time.png)

#### Figure 2 — Equal-duration normalized power

![Figure 2 — Equal-duration normalized power](output/power/02_matched_power.png)

Compares the first 700 seconds of both recordings on the same time and normalized-power scales. Dividing by each matched mean separates relative fluctuations from the difference in mean received power. This supports the primary matched-duration result.

[Open PNG](output/power/02_matched_power.png)

#### Figure 3 — Welch power spectral density

![Figure 3 — Welch power spectral density](output/power/03_welch_spectra.png)

Shows how relative power fluctuation variance is distributed across frequencies, using matched data, identical 50-second segments and 0.02 Hz frequency-bin spacing. Compare spectral levels and broad features rather than assigning peaks to a unique atmospheric cause. The interpolation and irregular timing limit high-frequency interpretation.

[Open PNG](output/power/03_welch_spectra.png)

#### Figure 4 — Normalized power distributions

![Figure 4 — Normalized power distributions](output/power/04_normalized_distribution.png)

Shared-bin probability densities compare the central distributions without bias from unequal sample counts. The empirical cumulative distribution uses all matched samples, including the tails. This supports interpretation of fluctuation spread and extreme observations.

[Open PNG](output/power/04_normalized_distribution.png)

#### Figure 5 — Scintillation evolution

![Figure 5 — Scintillation evolution](output/power/05_scintillation_by_window.png)

Each point represents a complete 50-second window. The daytime SI ranges from 0.02569 to 0.14517; nighttime ranges from 0.00277 to 0.00605 over its complete windows. Every daytime window exceeds every nighttime window in these data. This illustrates temporal variability and the persistence of the difference.

[Open PNG](output/power/05_scintillation_by_window.png)

#### Figure 6 — Windowed scintillation distributions

![Figure 6 — Windowed scintillation distributions](output/power/06_scintillation_comparison.png)

Box plots summarize the median, quartiles, means and outliers for all complete windows and for the matched subsets. The matched panel compares 14 windows per recording, while the full panel retains all 14 daytime and 29 nighttime windows. This is a complementary view of the temporal statistics, not an independent experiment.

[Open PNG](output/power/06_scintillation_comparison.png)

#### Figure 7 — Raw-sample outlier sensitivity

![Figure 7 — Raw-sample outlier sensitivity](output/power/07_outlier_sensitivity.png)

Compares SI from all original measurements against SI after excluding IQR-flagged samples. The unfiltered result is primary. The contrast persists after exclusion, so the observed difference is not explained solely by the flagged extremes. This does not establish that flagged measurements are errors.

[Open PNG](output/power/07_outlier_sensitivity.png)

The two additional numerical-study figures (8 and 9) are generated on
rerun as described in Validation. They are not embedded here until the
new output files have been generated and committed.

### Machine-readable outputs

raw_power_summary.csv reports original sample counts, timestamp spacing,
mean rate, raw sample-based SI and outlier sensitivity. Raw sample-based SI
weights samples equally; grid-based SI approximates equal-time weighting but
is affected by interpolation. power_summary.csv reports full/matched grid durations, samples, mean, variance,
SI, quantiles, IQR fences, flag rates and sensitivity. power_windows.csv
reports window statistics and membership in the matched comparison.
power_spectra.csv reports original FFT and matched Welch spectra.
interpolation_convergence.csv and window_sensitivity.csv contain the
additional numerical-study results described in Validation.

### Camera and synthetic outputs

Camera outputs are independent of the experimental received-power figures.
The frame diagnostic shows the original image, extracted signal, detection
mask and estimated centroid. The centroid trajectory displays motion in
pixel coordinates; the position/width time series tracks the detected spot;
the relative brightness plot shows uncalibrated camera signal. The
beam_tracking.csv file includes per-frame detection status, centroid, RMS
width and integrated signal. beam_summary.csv gives the detection fraction
and RMS beam wander in pixels. Do not interpret camera counts as watts or
pixel positions as physical distance without calibration. Default demo camera results are in output/demo/images/.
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
