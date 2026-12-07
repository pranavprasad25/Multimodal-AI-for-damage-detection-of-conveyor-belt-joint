"""Verify the sprint imports and optionally check the original sensor CSV."""

import argparse
import hashlib
import importlib
import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT.parent / "SIH26008-datasets"
SENSOR_CSV = Path("sensor/coal-mine-conveyor/dataset.csv")
EXPECTED_MD5 = "73e76d398eed7383bc34a7ca2f32b17b"
SPRINT_MODULES = ("numpy", "pandas", "sklearn", "joblib", "cv2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-data", action="store_true", help="verify the local CSV checksum")
    args = parser.parse_args()

    for name in SPRINT_MODULES:
        try:
            module = importlib.import_module(name)
        except (ImportError, OSError) as error:
            parser.exit(1, f"Could not import {name}: {error}\nInstall requirements.txt in the virtual environment.\n")
        print(f"{name} {module.__version__}")

    if args.check_data:
        data_dir = Path(os.environ.get("CONVEYOR_DATA_DIR") or DEFAULT_DATA_DIR).expanduser()
        csv_override = os.environ.get("CONVEYOR_CSV_PATH")
        csv_path = Path(csv_override).expanduser() if csv_override else data_dir / SENSOR_CSV
        csv_path = REPO_ROOT / csv_path
        try:
            with csv_path.open("rb") as source:
                checksum = hashlib.file_digest(source, "md5").hexdigest()
        except OSError as error:
            parser.exit(1, f"Cannot read {csv_path}: {error.strerror}. See Dataset setup in README.md.\n")
        if checksum != EXPECTED_MD5:
            parser.exit(1, f"CSV checksum mismatch for {csv_path}: expected {EXPECTED_MD5}, got {checksum}.\n")
        print(f"CSV checksum verified: {csv_path}")


if __name__ == "__main__":
    main()
