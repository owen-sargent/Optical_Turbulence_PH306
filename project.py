"""PH 306 final project entry point: no-input optical turbulence analysis."""

from pathlib import Path

SAMPLE_RATE_HZ = 50.0  # Common interpolation grid for real timestamps.
WINDOW_SECONDS = 50.0
POWER_UNIT = "mw"  # Confirmed by both supplied file headers.
POWER_COLUMN = 1
TIME_COLUMN = 0


def main() -> None:
    """Run verification and the default analysis with no interactive input.

    Notes
    -----
    Real files take priority when both are present. If neither is present,
    deterministic synthetic data exercise the entire analysis workflow.
    Supplying just one experimental file is an error, not a silent fallback.
    All output paths are relative to the project working directory.
    """
    from demo_data import generate_demo_data
    from main import run_images, run_power
    from validation import run_validation

    output = Path("output")
    run_validation(output / "validation")
    day = Path("Day_500m.txt")
    night = Path("Night_500m.txt")
    if day.is_file() != night.is_file():
        raise FileNotFoundError("Provide both experimental power files.")
    if day.is_file():
        print(f"Experimental input: unit={POWER_UNIT}, "
              f"power column={POWER_COLUMN}, timestamp column={TIME_COLUMN}.")
        run_power(day, night, output / "power", SAMPLE_RATE_HZ,
                  POWER_UNIT, POWER_COLUMN, WINDOW_SECONDS,
                  source=(f"LaiQa data | raw {POWER_UNIT}; "
                          f"{SAMPLE_RATE_HZ:g} Hz interpolation grid"),
                  time_column=TIME_COLUMN)
    else:
        print("SYNTHETIC DEMO ONLY: experimental input files not supplied.")
        root = output / "demo"
        day, night, images, background = generate_demo_data(root / "data")
        source = "SYNTHETIC DEMO — NOT EXPERIMENTAL DATA"
        run_power(day, night, root / "power", 100.0,
                  "dbm", -1, WINDOW_SECONDS, source=source,
                  time_column=None)
        run_images(images, root / "images", background_path=background,
                   source=source)


if __name__ == "__main__":
    main()
