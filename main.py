"""Command-line entry point for the PH 306 optical-turbulence starter project.

Run ``python main.py --help`` to list supported workflows. Outputs are saved
as PNG and CSV files and do not require interactive matplotlib windows.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from demo_data import generate_demo_data
from image_processing import CHANNELS, process_image_folder, process_video
from plotting import (
    plot_beam_diagnostics, plot_beam_tracking, plot_power_comparison,
    write_beam_csv, write_beam_summary, write_power_csv,
)
from study_reporting import run_studies
from power_analysis import (
    calculate_statistics, compute_power_spectrum, load_power_file,
    split_into_windows, robust_statistics, match_recordings,
)


def run_power(
    day_path: Path,
    night_path: Path,
    output_folder: Path,
    sample_rate_hz: float = 50.0,
    unit: str = "mw",
    power_column: int = 1,
    window_seconds: float = 50.0,
    source: str | None = None,
    time_column: int | None = 0,
) -> None:
    """Analyze and compare two real or synthetic optical-power files.

    Parameters
    ----------
    day_path, night_path : Path
        Two power-meter exports from the same laser link.
    output_folder : Path
        Destination for CSV files and nine PNG figures.
    sample_rate_hz : float, optional
        Uniform sample rate or interpolation-grid rate in Hz.
    unit : str, optional
        Unit of *input data*. Check the original text file; don't guess.
    power_column : int, optional
        Zero-based numeric column containing power; default is column 1.
    window_seconds : float, optional
        Non-overlapping statistical window length.
    source : str or None, optional
        Plot provenance; default reports the actual unit and grid rate.
    time_column : int or None, optional
        Original timestamp column in seconds.
    """
    recordings = [
        load_power_file(day_path, sample_rate_hz, unit, power_column,
                        "Daytime", time_column),
        load_power_file(night_path, sample_rate_hz, unit, power_column,
                        "Nighttime", time_column),
    ]
    if source is None:
        source = f"Input: {unit}; {sample_rate_hz:g} Hz grid"
    spectra = [compute_power_spectrum(series) for series in recordings]
    windows = [
        split_into_windows(series, window_seconds) for series in recordings
    ]
    plot_power_comparison(recordings, spectra, windows, output_folder,
                          window_seconds, source)
    write_power_csv(recordings, spectra, windows, output_folder,
                    window_seconds)
    matched = match_recordings(recordings, window_seconds)
    duration = len(matched[0].power_w) / sample_rate_hz
    print(f"Matched duration: {duration:.2f} s")
    for series, group in zip(recordings, windows):
        result = calculate_statistics(series.power_w)
        if series.raw_time_s is not None and series.raw_power_w is not None:
            raw = calculate_statistics(series.raw_power_w)
            elapsed = float(series.raw_time_s[-1])
            rate = (raw.count - 1) / elapsed
            print(f"{series.label} raw: {raw.count:,} samples, "
                  f"{elapsed:.3f} s, {rate:.3f} samples/s, "
                  f"sample SI={raw.scintillation_index:.6g}")
        robust = robust_statistics(series.power_w)
        trailing = result.count - sum(w.statistics.count for w in group)
        print(f"{series.label}: {result.count:,} samples, "
              f"{result.count / sample_rate_hz:.2f} s, "
              f"scintillation index = {result.scintillation_index:.6g}, "
              f"{len(group)} complete windows, {trailing} trailing samples, "
              f"{robust.flagged_percent:.2f}% IQR flags")
    run_studies(recordings, output_folder, window_seconds, source)
    print(f"Plots and CSV results saved in: {output_folder.resolve()}")


def run_images(
    input_folder: Path,
    output_folder: Path,
    channel: str = "red-excess",
    threshold_fraction: float = 0.25,
    fps: float = 1.0,
    background_path: Path | None = None,
    source: str = "Camera data (uncalibrated pixels and brightness).",
) -> None:
    """Analyze stored images of a laser spot on a screen.

    Parameters
    ----------
    input_folder : Path
        Directory with successive image files.
    output_folder : Path
        Destination for diagnostic/trajectory plots and CSV data.
    channel : str, optional
        Color mode for segmenting the laser spot.
    threshold_fraction : float, optional
        Signal detection threshold relative to maximum pixel response.
    fps : float, optional
        Frames per second of the original camera recording.
    background_path : Path or None, optional
        A matching image of the scene without the laser turned on.
    source : str, optional
        Provenance shown on every plot.
    """
    measurements, diagnostic = process_image_folder(
        input_folder, channel, threshold_fraction, fps, background_path,
    )
    plot_beam_diagnostics(diagnostic, output_folder, source)
    plot_beam_tracking(measurements, output_folder, source)
    write_beam_csv(measurements, output_folder)
    write_beam_summary(measurements, output_folder)
    detected = sum(int(m.detected) for m in measurements)
    print(f"Laser spot detected in {detected} of {len(measurements)} images.")
    print(f"Plots and CSV results saved in: {output_folder.resolve()}")


def run_video(
    video_path: Path,
    output_folder: Path,
    channel: str = "red-excess",
    threshold_fraction: float = 0.25,
    stride: int = 5,
    max_frames: int = 500,
    background_path: Path | None = None,
    source: str = "Camera data (uncalibrated pixels and brightness).",
) -> None:
    """Analyze a recorded video, producing the same reports as still images.

    Parameters
    ----------
    video_path : Path
        Existing video file supported by OpenCV.
    output_folder : Path
        Destination for plots and CSV results.
    channel : str, optional
        Color mode used for laser extraction.
    threshold_fraction : float, optional
        Relative brightness threshold.
    stride : int, optional
        Process every nth video frame.
    max_frames : int, optional
        Maximum number of processed frames (zero for unlimited).
    background_path : Path or None, optional
        Optional reference frame without the laser.
    source : str, optional
        Provenance shown on every plot.
    """
    measurements, diagnostic = process_video(
        video_path, channel, threshold_fraction, stride, max_frames,
        background_path,
    )
    plot_beam_diagnostics(diagnostic, output_folder, source)
    plot_beam_tracking(measurements, output_folder, source)
    write_beam_csv(measurements, output_folder)
    write_beam_summary(measurements, output_folder)
    detected = sum(int(m.detected) for m in measurements)
    print(f"Laser spot detected in {detected} of {len(measurements)} "
          "sampled video frames.")
    print(f"Plots and CSV results saved in: {output_folder.resolve()}")


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line interface for all analysis workflows.

    Returns
    -------
    argparse.ArgumentParser
        Parser containing power, images, video, and demo commands.
    """
    parser = argparse.ArgumentParser(
        description="PH 306: reusable optical power and camera-image analysis."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    power = commands.add_parser(
        "power", help="Analyze LaiQa optical-power files"
    )
    power.add_argument("--day", type=Path, default=Path("Day_500m.txt"))
    power.add_argument("--night", type=Path, default=Path("Night_500m.txt"))
    power.add_argument("--sample-rate", type=float, default=50.0)
    power.add_argument("--unit", choices=("dbm", "w", "mw", "uw", "nw"),
                       default="mw")
    power.add_argument("--power-column", type=int, default=1)
    power.add_argument("--time-column", type=int, default=0)
    power.add_argument("--window-seconds", type=float, default=50.0)
    power.add_argument("--output", type=Path, default=Path("output/power"))

    images = commands.add_parser(
        "images", help="Track a laser spot in saved images"
    )
    images.add_argument("--input", type=Path, default=Path("images"))
    images.add_argument("--fps", type=float, default=1.0)
    images.add_argument("--channel", choices=CHANNELS, default="red-excess")
    images.add_argument("--threshold", type=float, default=0.25)
    images.add_argument("--background", type=Path)
    images.add_argument("--output", type=Path, default=Path("output/images"))

    video = commands.add_parser(
        "video", help="Track a laser spot in an existing video"
    )
    video.add_argument("--input", required=True, type=Path)
    video.add_argument("--channel", choices=CHANNELS, default="red-excess")
    video.add_argument("--threshold", type=float, default=0.25)
    video.add_argument("--stride", type=int, default=5)
    video.add_argument("--max-frames", type=int, default=500)
    video.add_argument("--background", type=Path)
    video.add_argument("--output", type=Path, default=Path("output/video"))

    demo = commands.add_parser(
        "demo", help="Generate synthetic test data and all reports"
    )
    demo.add_argument("--output", type=Path, default=Path("demo_run"))
    return parser


def main() -> None:
    """Parse command-line settings and run the selected analysis."""
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "power":
            run_power(args.day, args.night, args.output, args.sample_rate,
                      args.unit, args.power_column, args.window_seconds,
                      source=(f"Input: {args.unit}; "
                              f"{args.sample_rate:g} Hz grid"),
                      time_column=args.time_column)
        elif args.command == "images":
            run_images(args.input, args.output, args.channel, args.threshold,
                       args.fps, args.background)
        elif args.command == "video":
            run_video(args.input, args.output, args.channel, args.threshold,
                      args.stride, args.max_frames, args.background)
        elif args.command == "demo":
            day, night, image_folder, background = generate_demo_data(
                args.output / "data"
            )
            print("SYNTHETIC DEMONSTRATION ONLY: no LaiQa measurements used.")
            run_power(day, night, args.output / "power", 100.0,
                      "dbm", -1, time_column=None,
                      source="SYNTHETIC DEMO — NOT EXPERIMENTAL DATA")
            run_images(image_folder, args.output / "images",
                       background_path=background,
                       source="SYNTHETIC DEMO — NOT EXPERIMENTAL DATA")
    except (ValueError, FileNotFoundError, NotADirectoryError) as error:
        parser.exit(status=2, message=f"Analysis error: {error}\n")


if __name__ == "__main__":
    main()
