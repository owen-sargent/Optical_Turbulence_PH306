# PH 306 Optical Turbulence — Python Starter Project

## 1. Folder layout

```text
Optical_Turbulence_PH306/
│
├── main.py                  # Choose an analysis from the terminal
├── power_analysis.py        # Power input, statistics, FFT, scintillation index
├── image_processing.py      # Laser spot finder, centroids, spot sizes, video
├── plotting.py              # Figures and CSV result files
├── demo_data.py             # Clearly labeled SYNTHETIC data for testing
├── requirements.txt         # Python packages
├── mypy.ini                 # Static type-checker settings
├── README.md                # This file
├── tests/
│   └── test_analysis.py
│
├── Day_500m.txt             # Add this after extracting the LaiQa RAR
├── Night_500m.txt           # Add this after extracting the LaiQa RAR
├── images/                  # Optional: future camera images
│   ├── frame_0001.png
│   └── frame_0002.png
└── output/                  # Created automatically by the program
```

It is also fine to store camera images in the main project folder and use `--input .` instead of `--input images`.

## 2. Start with a working demonstration

Run this *before* using experimental data:

```powershell
python main.py demo
```

It creates **synthetic demo files**, including fake day/night measurements and colored laser spots on simulated white paper, then runs both analysis pipelines. The plots appear in `demo_run/power/` and `demo_run/images/`.

**These are not real atmospheric-turbulence data.** Do not use the synthetic outputs as scientific results. Their only purpose is to show that the code works and to help you understand the plots.

You can also run automated checks:

```powershell
python -m pytest -q
```

## 3. Analyze the LaiQa optical-power dataset

**Source:** [LaiQa 500-meter free-space optical link dataset](https://zenodo.org/records/15776230) (DOI: 10.5281/zenodo.15776230).

Download the daytime and nighttime raw measurements from Zenodo and extract the archives if necessary (7-Zip or WinRAR can open `.rar` files on Windows). Put the resulting `Day_500m.txt` and `Night_500m.txt` in **the same folder as `main.py`**. If the downloaded files have different names, supply their exact paths with `--day` and `--night`.

The dataset README reports:

- Laser wavelength: **1550 nm**
- Link length: **500 m**
- Power-monitor sampling rate: **100 Hz**
- Separate daytime and nighttime records
- Statistical analysis in **50-second windows** (5,000 samples each)

**Check units before running.** The public paper plots results in **dBm**, but that does not by itself guarantee that the raw exported TXT values are stored in dBm. Examine the first several actual data rows to verify the file's units and column structure; adjust `--unit` and `--power-column` accordingly.

If the source files contain optical power in **dBm**:

```powershell
python main.py power --unit dbm
```

If the raw source values are actually in **watts**:

```powershell
python main.py power --unit w
```

If the last numeric column is not the power column, select another **zero-based** index. For example, if the power is the second numeric column:

```powershell
python main.py power --unit dbm --power-column 1
```

To specify other paths explicitly:

```powershell
python main.py power --day "data\Day_500m.txt" --night "data\Night_500m.txt" --sample-rate 100 --window-seconds 50 --output output/power
```

The basic loader supports whitespace-, tab-, comma-, and semicolon-separated numeric records, skipping text headers and selecting the most common numeric row width. By default, it uses the **last numeric field** on each row and constructs times from the supplied sampling rate. If the archive contains timestamps, extra measurement channels, or unusual formatting, you may need to modify `load_power_file()` after inspecting the actual file. The raw TXT archives were **not available for direct parser testing when this starter was built**; the parser was validated with synthetic and small sample files.

### Output files

All automatically appear in `output/power/`:

| File | Contents |
|---|---|
| `01_power_vs_time.png` | Day/night power traces in dBm |
| `02_fft_spectra.png` | FFT-based normalized power spectral densities |
| `03_normalized_power_histogram.png` | Distribution of power divided by mean power |
| `04_scintillation_by_window.png` | Scintillation index of each 50-second window |
| `05_scintillation_comparison.png` | Distribution of window scintillation indices |
| `power_summary.csv` | Whole-file mean, variance, standard deviation, scintillation index |
| `power_windows.csv` | Statistics for each complete 50-second window |
| `power_spectra.csv` | Frequencies and normalized spectral density |

### Physics behind the calculations

The received power is converted to **linear watts before computing statistics**. The scintillation index is

\[
\sigma_I^2 = \frac{\langle P^2 \rangle - \langle P \rangle^2}{\langle P \rangle^2}
= \frac{\operatorname{Var}(P)}{\langle P \rangle^2}.
\]

FFT analysis uses `numpy.fft.rfft` on **mean-subtracted power** with a Hann window. The spectra are divided by mean power squared so daytime/nighttime traces can be compared despite different average power. The 100 Hz sampling frequency gives a **50 Hz Nyquist frequency**; a single complete 50-second window has **0.02 Hz frequency-bin spacing**. In this starter, the FFT is calculated over **each full recording**, whereas the scintillation statistics are calculated both over full recordings and separate 50-second windows. The FFT frequency-bin spacing for a full recording therefore depends on its length.

The README for the experimental dataset also reports estimates of the refractive-index structure parameter. This starter **does not** estimate that quantity. Power fluctuations may include turbulence, pointing jitter, and mechanical disturbances; FFT peaks alone do not identify their physical cause.

## 4. Process laser-spot images (future Physics 499)

**Important:** the LaiQa `.txt` files do not contain camera images. Image processing is a separate, future-facing pipeline that can run with **PNG, JPG, BMP, and TIFF** camera frames.

Put images in `images/` (or point `--input` at another folder) with sortable names such as `frame_0001.png`, `frame_0002.png`, etc.

For **a red laser spot on white paper**:

```powershell
python main.py images --input images --channel red-excess --fps 240
```

For a **green laser**:

```powershell
python main.py images --input images --channel green-excess --fps 240
```

For a **bright white spot against a dark background**:

```powershell
python main.py images --input images --channel luminance --fps 240
```

For a reference photo of the background without the laser:

```powershell
python main.py images --input images --channel red-excess --background blank_paper.png --fps 240
```

`--fps` should be the **original frame acquisition rate** if you want scientifically meaningful timing. The default of 1 frame/second is only a placeholder. For slow-motion exports, playback frame rate may differ from actual acquisition rate.

The image pipeline:

1. Converts each image into a laser-response map; color-excess options reduce the contribution from white paper.
2. Subtracts a reference/background estimate.
3. Thresholds the image and selects the connected region with the most integrated signal.
4. Measures the laser spot's **intensity-weighted centroid** `(x, y)` and **RMS spot widths** in pixels.
5. Produces spot-tracking plots and a CSV for later statistical analysis.

Results appear under `output/images/`:

| File | Contents |
|---|---|
| `01_frame_diagnostic.png` | Original image, extracted signal, detected mask |
| `02_centroid_trajectory.png` | Beam center moving across the camera frame |
| `03_position_and_width.png` | x/y centroid and RMS beam widths vs. time |
| `04_relative_brightness.png` | Integrated background-corrected image brightness |
| `beam_tracking.csv` | Numerical image measurements, one row per frame |

Coordinates and widths are in **pixels**, not millimeters; add a camera calibration before interpreting them as physical distances. Camera brightness is **not calibrated optical power**, and changing camera exposure can change its value.

**Tip:** look at `01_frame_diagnostic.png` first. If the selected mask misses the spot, try another `--channel` or adjust `--threshold` (default 0.25), for example:

```powershell
python main.py images --input images --threshold 0.40
```

## 5. Analyze a saved video

You can also analyze an already-recorded MP4/MOV/AVI file through OpenCV. This does **not** operate your camera or record new footage.

```powershell
python main.py video --input "laser_recording.mp4" --channel red-excess --stride 5 --max-frames 500
```

This processes every fifth video frame, up to 500 processed frames, and produces the same image figures and CSV in `output/video/`. Use `--stride 1` for every frame and `--max-frames 0` to remove the limit. Video timestamps come from the file's playback rate: carefully check time scaling for edited slow-motion exports.

## 6. Type checking and testing

All project functions have return type hints and docstrings. The numerical arrays use `numpy.typing.NDArray` where useful.

```powershell
python -m pytest -q
python -m mypy --config-file mypy.ini main.py power_analysis.py image_processing.py plotting.py demo_data.py
```

If you edit a function, rerun both commands. Libraries (especially OpenCV and SciPy) can have different levels of available type information across versions; `mypy.ini` includes narrow exceptions for missing import annotations.

## 7. Where to expand the code next year

| File | Suggested future work |
|---|---|
| `power_analysis.py` | Timestamp handling, sensor calibration, uncertainty, Welch spectra, filters |
| `image_processing.py` | ROI selection, reference calibration, image stabilization, saturation detection |
| `plotting.py` | Publication-ready figures, cross-correlation, error bars, comparisons |
| `main.py` | Command-line options for your actual Physics 499 camera and experiment |
| `tests/test_analysis.py` | Validation against measured beam positions and laboratory calibration data |

The modules intentionally separate **physics calculations**, **camera extraction**, and **plotting**, so you can change the input format without rewriting the full analysis.

## Limitations

- **Do not treat these calculations as proof that a particular fluctuation is caused by atmospheric turbulence.** Mechanical motion, pointing error, or exposure changes may also contribute.
- Phase screens, PDE propagation, and refractive-index parameter inference are **out of scope** for this starter.
- No experimental figure has been generated from the real LaiQa data until you supply the extracted raw files.
- The synthetic demo produces visually plausible plots only to exercise the code, not scientifically validated atmospheric simulations.

**Dataset citation:** Kourelias et al., *DS3 Intra-campus and Inter-campus FSO links characterization campaign for polarization-encoded QKD*, Zenodo (2025), DOI: [10.5281/zenodo.15776230](https://doi.org/10.5281/zenodo.15776230).
