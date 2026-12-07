"""Generate clearly labeled synthetic measurements for testing the project.

The demo is for debugging and classroom demonstrations only. It is not LaiQa
experimental data and should never be presented as observational evidence.
"""

from __future__ import annotations

from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from PIL import Image

FloatArray: TypeAlias = NDArray[np.float64]


def generate_demo_data(folder: Path) -> tuple[Path, Path, Path, Path]:
    """Create synthetic daytime/nighttime time series and laser-spot images.

    Parameters
    ----------
    folder : Path
        Destination containing ``Day_500m.txt``, ``Night_500m.txt``,
        an ``images`` subdirectory, and a blank background frame.

    Returns
    -------
    tuple[Path, Path, Path, Path]
        Day file, night file, image directory, background image path.

    Notes
    -----
    This data has artificial sinusoidal and random fluctuations and is *not*
    a model validated against real atmospheric turbulence. Values are stored
    in dBm solely to exercise the real-data pipeline.
    """
    folder.mkdir(parents=True, exist_ok=True)
    image_folder = folder / "images"
    image_folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    sample_rate = 100.0

    def _series(
        base_dbm: float, fluctuation: float, samples: int,
    ) -> FloatArray:
        """Construct synthetic mean power with oscillations and random noise.

        Parameters
        ----------
        base_dbm : float
            Approximate mean power level.
        fluctuation : float
            Relative fluctuation amplitude.
        samples : int
            Number of synthetic measurements.

        Returns
        -------
        FloatArray
            Synthetic optical power, stored in dBm.
        """
        time = np.arange(samples, dtype=np.float64) / sample_rate
        mean_w = 1e-3 * 10.0 ** (base_dbm / 10.0)
        noise = (0.9 * rng.standard_normal(samples)
                 + 0.3 * np.sin(2 * np.pi * 2.3 * time)
                 + 0.15 * np.sin(2 * np.pi * 6.0 * time))
        relative = 1.0 + fluctuation * noise
        linear = np.maximum(mean_w * relative, 1e-15)
        return np.asarray(10.0 * np.log10(linear / 1e-3), dtype=np.float64)

    day = folder / "Day_500m.txt"
    night = folder / "Night_500m.txt"
    np.savetxt(day, _series(-26.0, 0.17, 21_250), fmt="%.10g",
               header="SYNTHETIC DEMO dBm")
    np.savetxt(night, _series(-20.0, 0.05, 15_000), fmt="%.10g",
               header="SYNTHETIC DEMO dBm")

    height, width = 190, 260
    yy, xx = np.mgrid[:height, :width]
    background = np.full((height, width, 3), 225, dtype=np.uint8)
    background_path = folder / "blank_paper.png"
    Image.fromarray(background).save(background_path)
    for index in range(24):
        center_x = 130.0 + 23.0 * np.sin(index / 5.0)
        center_y = 93.0 + 13.0 * np.cos(index / 5.0)
        radius_squared = (xx - center_x)**2 + (yy - center_y)**2
        spot = np.exp(-radius_squared / (2 * 7.0**2))
        rgb = background.astype(np.float64).copy()
        rgb[:, :, 0] = np.minimum(255.0, rgb[:, :, 0] + 34.0 * spot)
        rgb[:, :, 1] = np.maximum(0.0, rgb[:, :, 1] - 215.0 * spot)
        rgb[:, :, 2] = np.maximum(0.0, rgb[:, :, 2] - 215.0 * spot)
        Image.fromarray(rgb.astype(np.uint8)).save(
            image_folder / f"frame_{index:04d}.png"
        )
    return day, night, image_folder, background_path
