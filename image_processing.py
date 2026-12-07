"""Track laser-spot position and size in still images or video frames.

The LaiQa power-meter data do not contain images. This independent module is
intended for a future camera-based experiment. Pixel measurements are not
physical distances until a camera calibration is supplied.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy.ndimage import label as label_components

FloatArray: TypeAlias = NDArray[np.float64]
BoolArray: TypeAlias = NDArray[np.bool_]

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
CHANNELS = (
    "luminance", "red", "green", "blue",
    "red-excess", "green-excess", "blue-excess",
)


@dataclass(frozen=True)
class BeamMeasurement:
    """Intensity-weighted measurements from one video or image frame.

    Attributes
    ----------
    frame_index : int
        Frame or image position in the sequence.
    time_s : float
        Approximate elapsed seconds.
    centroid_x_px, centroid_y_px : float
        Intensity-weighted laser position (x rightward; y downward).
    sigma_x_px, sigma_y_px : float
        Intensity-weighted RMS widths in image pixels.
    integrated_signal : float
        Sum of background-corrected signal inside the detected spot.
        Not calibrated optical power.
    detected : bool
        Whether a sufficiently large bright spot was found.
    """

    frame_index: int
    time_s: float
    centroid_x_px: float
    centroid_y_px: float
    sigma_x_px: float
    sigma_y_px: float
    integrated_signal: float
    detected: bool


@dataclass(frozen=True)
class FrameDiagnostic:
    """Diagnostic arrays used to inspect the segmentation process.

    Attributes
    ----------
    rgb : FloatArray
        Original frame as an RGB floating-point array.
    signal : FloatArray
        Background-corrected two-dimensional signal image.
    mask : BoolArray
        Boolean mask identifying the selected spot.
    measurement : BeamMeasurement
        Laser measurement corresponding to the frame.
    """

    rgb: FloatArray
    signal: FloatArray
    mask: BoolArray
    measurement: BeamMeasurement


def read_image(path: Path) -> FloatArray:
    """Read a camera image, returning an RGB array.

    Parameters
    ----------
    path : Path
        PNG, JPEG, BMP, or TIFF camera frame.

    Returns
    -------
    FloatArray
        Array of shape (height, width, 3); RGB intensities.
    """
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float64)
    return rgb


def image_signal(rgb: FloatArray, channel: str = "red-excess") -> FloatArray:
    """Extract a laser-spot signal from an RGB image.

    Parameters
    ----------
    rgb : FloatArray
        Camera image with shape (height, width, 3).
    channel : str, optional
        ``red-excess`` suppresses neutral white-paper backgrounds for a red
        laser. Green/blue variants work for corresponding colored beams.
        ``luminance`` works for bright monochrome spots on dark backgrounds.

    Returns
    -------
    FloatArray
        Two-dimensional nonnegative image response.
    """
    pixels = np.asarray(rgb, dtype=np.float64)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("Expected an RGB image of shape (height, width, 3).")
    if channel == "luminance":
        response = (0.2126 * pixels[:, :, 0]
                    + 0.7152 * pixels[:, :, 1]
                    + 0.0722 * pixels[:, :, 2])
    elif channel in ("red", "green", "blue"):
        response = pixels[:, :, ("red", "green", "blue").index(channel)]
    elif channel in ("red-excess", "green-excess", "blue-excess"):
        index = ("red-excess", "green-excess", "blue-excess").index(channel)
        others = [value for value in (0, 1, 2) if value != index]
        response = pixels[:, :, index] - 0.5 * (
            pixels[:, :, others[0]] + pixels[:, :, others[1]]
        )
    else:
        raise ValueError(
            f"Unknown color mode '{channel}'. Choose from {CHANNELS}."
        )
    return np.asarray(np.maximum(response, 0.0), dtype=np.float64)


def detect_laser_spot(
    rgb: FloatArray,
    frame_index: int,
    time_s: float,
    channel: str = "red-excess",
    threshold_fraction: float = 0.25,
    background_rgb: FloatArray | None = None,
    minimum_pixels: int = 4,
) -> FrameDiagnostic:
    """Identify a bright laser spot and measure its intensity-weighted moments.

    Parameters
    ----------
    rgb : FloatArray
        RGB camera frame.
    frame_index : int
        Frame number.
    time_s : float
        Elapsed time for the frame, in seconds.
    channel : str, optional
        Color mode used to isolate the spot from its background.
    threshold_fraction : float, optional
        Signal threshold relative to the brightest pixel, between zero and one.
    background_rgb : FloatArray or None, optional
        Reference image recorded without the laser. Subtracted from the image
        response if supplied. Must have the same shape as the input frame.
    minimum_pixels : int, optional
        Minimum number of connected pixels accepted as a detected spot.

    Returns
    -------
    FrameDiagnostic
        Signal map, selected component mask, and spot centroid/widths.

    Notes
    -----
    A low-percentile background is removed before thresholding. If multiple
    bright connected regions remain, the one containing the most total signal
    is selected. The reported brightness is in camera counts, not watts.
    """
    if not 0.0 < threshold_fraction < 1.0:
        raise ValueError("threshold_fraction must be between 0 and 1.")
    if minimum_pixels < 1:
        raise ValueError("minimum_pixels must be at least one.")
    response = image_signal(rgb, channel)
    if background_rgb is not None:
        if background_rgb.shape != rgb.shape:
            raise ValueError("Background must match camera dimensions.")
        response = np.maximum(
            response - image_signal(background_rgb, channel), 0.0
        )
    else:
        floor = float(np.percentile(response, 40.0))
        response = np.maximum(response - floor, 0.0)

    maximum = float(np.max(response))
    empty = np.zeros(response.shape, dtype=np.bool_)
    if maximum <= 1e-12:
        measurement = BeamMeasurement(
            frame_index,
            time_s,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            0.0,
            False
        )
        return FrameDiagnostic(rgb, response, empty, measurement)

    candidates = response >= (maximum * threshold_fraction)
    labels, number = label_components(candidates)
    flat = np.asarray(labels, dtype=np.intp).ravel()
    counts = np.bincount(flat, minlength=number + 1)
    strengths = np.bincount(flat, weights=response.ravel(),
                            minlength=number + 1)
    strengths[counts < minimum_pixels] = 0.0
    strengths[0] = 0.0
    best = int(np.argmax(strengths))
    if strengths[best] <= 0.0:
        measurement = BeamMeasurement(
            frame_index,
            time_s,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            0.0,
            False
        )
        return FrameDiagnostic(rgb, response, empty, measurement)
    best_mask = labels == best

    yy, xx = np.nonzero(best_mask)
    weights = response[best_mask]
    total = float(np.sum(weights))
    center_x = float(np.dot(xx.astype(np.float64), weights) / total)
    center_y = float(np.dot(yy.astype(np.float64), weights) / total)
    sigma_x = float(np.sqrt(np.dot((xx - center_x)**2, weights) / total))
    sigma_y = float(np.sqrt(np.dot((yy - center_y)**2, weights) / total))
    result = BeamMeasurement(frame_index, time_s, center_x, center_y,
                             sigma_x, sigma_y, total, True)
    return FrameDiagnostic(rgb, response, best_mask, result)


def image_paths(folder: Path) -> list[Path]:
    """Find camera image files in one folder, sorted by filename.

    Parameters
    ----------
    folder : Path
        Directory containing image files.

    Returns
    -------
    list[Path]
        Alphabetically sorted supported images.
    """
    if not folder.is_dir():
        raise NotADirectoryError(f"Image directory not found: {folder}")
    return sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def process_image_folder(
    folder: Path,
    channel: str = "red-excess",
    threshold_fraction: float = 0.25,
    frame_rate_hz: float = 1.0,
    background_path: Path | None = None,
) -> tuple[list[BeamMeasurement], FrameDiagnostic]:
    """Analyze a directory of still camera frames as a time sequence.

    Parameters
    ----------
    folder : Path
        Directory of ordered image files; filenames define frame order.
    channel : str, optional
        Color extraction mode.
    threshold_fraction : float, optional
        Relative intensity threshold used for spot detection.
    frame_rate_hz : float, optional
        Actual frame rate of the original recording, in frames/second.
    background_path : Path or None, optional
        Optional image of the same scene without the laser spot.

    Returns
    -------
    tuple[list[BeamMeasurement], FrameDiagnostic]
        Frame-by-frame measurements and first-frame diagnostic arrays.
    """
    if frame_rate_hz <= 0.0:
        raise ValueError("Frame rate must be positive.")
    paths = image_paths(folder)
    if background_path is not None:
        paths = [
            path for path in paths
            if path.resolve() != background_path.resolve()
        ]
    if not paths:
        raise ValueError(f"No supported camera images were found in {folder}.")
    background = (
        read_image(background_path) if background_path is not None else None
    )
    measurements: list[BeamMeasurement] = []
    first: FrameDiagnostic | None = None
    for index, path in enumerate(paths):
        diagnostic = detect_laser_spot(
            read_image(path), index, index / frame_rate_hz,
            channel, threshold_fraction, background,
        )
        if first is None:
            first = diagnostic
        measurements.append(diagnostic.measurement)
    assert first is not None
    return measurements, first


def _video_frames(
    path: Path, stride: int, max_frames: int,
) -> Iterator[tuple[int, float, FloatArray]]:
    """Yield sampled RGB frames and their approximate timestamps from a video.

    Parameters
    ----------
    path : Path
        Local video file readable by OpenCV (e.g. MP4 or MOV).
    stride : int
        Analyze every ``stride``-th frame; frames between are skipped.
    max_frames : int
        Number of frames to analyze, or zero for no limit.

    Yields
    ------
    tuple[int, float, FloatArray]
        Original frame number, elapsed time in seconds, RGB image.
    """
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Unable to open video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0.0:
        capture.release()
        raise ValueError("Video FPS unavailable; export still images instead.")
    index = 0
    kept = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            if index % stride == 0:
                rgb = np.asarray(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), dtype=np.float64
                )
                yield index, index / fps, rgb
                kept += 1
                if max_frames and kept >= max_frames:
                    break
            index += 1
    finally:
        capture.release()


def process_video(
    path: Path,
    channel: str = "red-excess",
    threshold_fraction: float = 0.25,
    stride: int = 5,
    max_frames: int = 500,
    background_path: Path | None = None,
) -> tuple[list[BeamMeasurement], FrameDiagnostic]:
    """Analyze laser-spot movement in a previously recorded video.

    Parameters
    ----------
    path : Path
        MP4/MOV/AVI input video.
    channel : str, optional
        Laser-color extraction mode.
    threshold_fraction : float, optional
        Relative brightness cutoff for segmentation.
    stride : int, optional
        Analyze every nth video frame to reduce computation.
    max_frames : int, optional
        Maximum processed frames; zero means no limit.
    background_path : Path or None, optional
        Still camera frame recorded with the laser turned off.

    Returns
    -------
    tuple[list[BeamMeasurement], FrameDiagnostic]
        Spot measurements and first processed frame for plotting.
    """
    if stride < 1 or max_frames < 0:
        raise ValueError("stride must be positive and max_frames nonnegative.")
    background = (
        read_image(background_path) if background_path is not None else None
    )
    first: FrameDiagnostic | None = None
    measurements: list[BeamMeasurement] = []
    for index, time_s, rgb in _video_frames(path, stride, max_frames):
        diagnostic = detect_laser_spot(
            rgb, index, time_s, channel, threshold_fraction, background,
        )
        if first is None:
            first = diagnostic
        measurements.append(diagnostic.measurement)
    if first is None:
        raise ValueError("Video contains no readable frames.")
    return measurements, first
