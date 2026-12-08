"""Preprocess the coal-mine conveyor sensor CSV and save a reproducible split.

Implements TODO T08 (reproducible sensor CSV preprocessing) and T09
(seeded stratified split and leakage checks) for issue #42.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT.parent / "SIH26008-datasets"
SENSOR_CSV = Path("sensor/coal-mine-conveyor/dataset.csv")
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed"
EXPECTED_MD5 = "73e76d398eed7383bc34a7ca2f32b17b"

DEFAULT_SEED = 42
DEFAULT_TEST_SIZE = 0.2

RAW_TO_NORMALIZED_FEATURES: Dict[str, str] = {
    "皮带速度m/s": "belt_speed_mps",
    "电机温度℃": "motor_temp_c",
    "电机电流A": "motor_current_a",
}
RAW_TARGET_COLUMN = "皮带运行状态"
TARGET_COLUMN = "operating_state"

FEATURE_COLUMNS: Tuple[str, ...] = (
    "belt_speed_mps",
    "motor_temp_c",
    "motor_current_a",
)

FEATURE_UNITS: Dict[str, str] = {
    "belt_speed_mps": "m/s",
    "motor_temp_c": "°C",
    "motor_current_a": "A",
}

LABEL_MAP: Dict[str, str] = {
    "正常": "normal",
    "打滑": "slip",
    "跑偏": "misalignment",
    "高温": "high_temperature",
    "断带": "belt_break",
}


def resolve_input_csv_path(input_override: Optional[Path] = None) -> Path:
    """Resolve the raw sensor CSV path using CLI override or repo conventions."""
    if input_override is not None:
        candidate = input_override.expanduser()
        return candidate if candidate.is_absolute() else (REPO_ROOT / candidate)

    csv_override = os.environ.get("CONVEYOR_CSV_PATH")
    if csv_override:
        candidate = Path(csv_override).expanduser()
        return candidate if candidate.is_absolute() else (REPO_ROOT / candidate)

    data_dir = Path(os.environ.get("CONVEYOR_DATA_DIR") or DEFAULT_DATA_DIR).expanduser()
    if not data_dir.is_absolute():
        data_dir = REPO_ROOT / data_dir
    return data_dir / SENSOR_CSV


def compute_md5(path: Path) -> str:
    """Return the lowercase MD5 hex digest of a file."""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_finite_float(value: Any) -> Optional[float]:
    """Parse a scalar value into a finite float, or return None if invalid."""
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        value = stripped
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def preprocess_dataframe(
    raw_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Validate and normalize raw sensor rows without modifying the source.

    Returns:
        (prepared_df, rejected_df) where ``prepared_df`` contains
        ``source_row_id``, the three agreed numeric features, and
        ``operating_state``.
    """
    normalized_raw = raw_df.rename(columns=lambda c: str(c).strip())
    required_raw_cols = list(RAW_TO_NORMALIZED_FEATURES.keys()) + [RAW_TARGET_COLUMN]
    missing_cols = [col for col in required_raw_cols if col not in normalized_raw.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required column(s) in source CSV: {missing_cols}. "
            f"Found columns: {list(normalized_raw.columns)}"
        )

    prepared_records: List[Dict[str, Any]] = []
    rejected_records: List[Dict[str, Any]] = []

    for row_idx, row in enumerate(normalized_raw.to_dict(orient="records")):
        reasons: List[str] = []
        parsed_features: Dict[str, float] = {}

        for raw_col, norm_col in RAW_TO_NORMALIZED_FEATURES.items():
            parsed = _parse_finite_float(row.get(raw_col))
            if parsed is None:
                reasons.append(f"invalid_or_missing_{norm_col}")
            else:
                parsed_features[norm_col] = parsed

        raw_label = row.get(RAW_TARGET_COLUMN)
        mapped_label: Optional[str] = None
        if pd.isna(raw_label) or not str(raw_label).strip():
            reasons.append("missing_operating_state")
        else:
            cleaned_label = str(raw_label).strip()
            mapped_label = LABEL_MAP.get(cleaned_label)
            if mapped_label is None:
                reasons.append(f"unknown_operating_state:{cleaned_label}")

        if reasons:
            rejected_records.append(
                {
                    "source_row_id": row_idx,
                    "reason": ";".join(reasons),
                    **{col: row.get(col) for col in required_raw_cols},
                }
            )
            continue

        prepared_records.append(
            {
                "source_row_id": row_idx,
                **parsed_features,
                TARGET_COLUMN: mapped_label,
            }
        )

    prepared_columns = ["source_row_id", *FEATURE_COLUMNS, TARGET_COLUMN]
    rejected_columns = ["source_row_id", "reason", *required_raw_cols]

    prepared_df = pd.DataFrame(prepared_records, columns=prepared_columns)
    rejected_df = pd.DataFrame(rejected_records, columns=rejected_columns)
    return prepared_df, rejected_df


def create_stratified_split(
    prepared_df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
    test_size: float = DEFAULT_TEST_SIZE,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Create a deterministic stratified train/test split and check for leakage."""
    if prepared_df.empty:
        raise ValueError("Cannot split an empty prepared dataset.")
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}.")

    train_df, test_df = train_test_split(
        prepared_df,
        test_size=test_size,
        random_state=seed,
        stratify=prepared_df[TARGET_COLUMN],
    )
    train_df = train_df.sort_values("source_row_id").reset_index(drop=True)
    test_df = test_df.sort_values("source_row_id").reset_index(drop=True)

    train_ids = train_df["source_row_id"].astype(int).tolist()
    test_ids = test_df["source_row_id"].astype(int).tolist()
    shared_ids = sorted(set(train_ids).intersection(test_ids))
    if shared_ids:
        raise AssertionError(f"Train and test splits share row IDs: {shared_ids}")

    feature_list = list(FEATURE_COLUMNS)
    train_unique = train_df[feature_list].drop_duplicates()
    test_unique = test_df[feature_list].drop_duplicates()
    cross_split_dups = int(
        pd.merge(train_unique, test_unique, on=feature_list, how="inner").shape[0]
    )
    total_feature_dups = int(prepared_df.duplicated(subset=feature_list).sum())

    leakage_report = {
        "shared_row_ids_count": len(shared_ids),
        "within_dataset_exact_feature_duplicates": total_feature_dups,
        "cross_split_exact_feature_duplicates": cross_split_dups,
        "has_run_or_machine_id": False,
        "split_strategy": "stratified_row_level",
        "future_grouped_split_key": "run_id or machine_id (required when available)",
        "limitations": (
            "The source coal-mine conveyor CSV has no timestamps, machine IDs, or "
            "run IDs. Splitting is exploratory at the row level and cannot verify "
            "independence across operating runs."
        ),
    }
    return train_df, test_df, leakage_report


def prepare_sensor_data(
    input_path: Path,
    output_dir: Path,
    seed: int = DEFAULT_SEED,
    test_size: float = DEFAULT_TEST_SIZE,
    verify_checksum: bool = False,
) -> Dict[str, Any]:
    """Run end-to-end preprocessing, splitting, and manifest export."""
    if not input_path.exists() or not input_path.is_file():
        raise FileNotFoundError(
            f"Sensor CSV not found: {input_path}. "
            "See Dataset setup in README.md or pass --input."
        )

    source_md5 = compute_md5(input_path)
    if verify_checksum and source_md5 != EXPECTED_MD5:
        raise ValueError(
            f"CSV checksum mismatch for {input_path}: "
            f"expected {EXPECTED_MD5}, got {source_md5}."
        )

    raw_df = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    prepared_df, rejected_df = preprocess_dataframe(raw_df)
    if prepared_df.empty:
        raise ValueError(
            f"All {len(raw_df)} rows from {input_path} were rejected during validation."
        )

    train_df, test_df, leakage_report = create_stratified_split(
        prepared_df, seed=seed, test_size=test_size
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    prepared_path = output_dir / "sensor_prepared.csv"
    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    rejected_path = output_dir / "rejected_rows.csv"
    manifest_path = output_dir / "split_manifest.json"

    prepared_df.to_csv(prepared_path, index=False)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    rejected_df.to_csv(rejected_path, index=False)

    manifest: Dict[str, Any] = {
        "source_csv": str(input_path),
        "source_md5": source_md5,
        "expected_figshare_md5": EXPECTED_MD5,
        "matches_figshare_v1_md5": source_md5 == EXPECTED_MD5,
        "seed": seed,
        "test_size": test_size,
        "total_raw_rows": int(len(raw_df)),
        "valid_rows": int(len(prepared_df)),
        "rejected_rows": int(len(rejected_df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "feature_columns": list(FEATURE_COLUMNS),
        "feature_units": FEATURE_UNITS,
        "raw_to_normalized_features": RAW_TO_NORMALIZED_FEATURES,
        "raw_target_column": RAW_TARGET_COLUMN,
        "target_column": TARGET_COLUMN,
        "label_map": LABEL_MAP,
        "class_counts": {
            "all": prepared_df[TARGET_COLUMN].value_counts().sort_index().to_dict(),
            "train": train_df[TARGET_COLUMN].value_counts().sort_index().to_dict(),
            "test": test_df[TARGET_COLUMN].value_counts().sort_index().to_dict(),
        },
        "train_row_ids": train_df["source_row_id"].astype(int).tolist(),
        "test_row_ids": test_df["source_row_id"].astype(int).tolist(),
        "leakage_checks": leakage_report,
        "artifacts": {
            "prepared_csv": str(prepared_path),
            "train_csv": str(train_path),
            "test_csv": str(test_path),
            "rejected_rows_csv": str(rejected_path),
        },
    }

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for sensor CSV preprocessing."""
    parser = argparse.ArgumentParser(
        description="Preprocess the coal-mine conveyor CSV and save a reproducible train/test split."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=None,
        help=(
            "Path to the raw coal-mine conveyor CSV. Defaults to CONVEYOR_CSV_PATH, "
            "CONVEYOR_DATA_DIR/sensor/coal-mine-conveyor/dataset.csv, or "
            "../SIH26008-datasets/sensor/coal-mine-conveyor/dataset.csv."
        ),
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for prepared tables and split manifest (default: data/processed).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for stratified splitting (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=DEFAULT_TEST_SIZE,
        help=f"Fraction of valid rows reserved for the test split (default: {DEFAULT_TEST_SIZE}).",
    )
    parser.add_argument(
        "--verify-checksum",
        action="store_true",
        help="Fail if the input CSV MD5 does not match the Figshare v1 checksum.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    input_path = resolve_input_csv_path(args.input)
    output_dir = args.output_dir.expanduser()
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir

    try:
        manifest = prepare_sensor_data(
            input_path=input_path,
            output_dir=output_dir,
            seed=args.seed,
            test_size=args.test_size,
            verify_checksum=args.verify_checksum,
        )
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(
        f"Prepared {manifest['valid_rows']}/{manifest['total_raw_rows']} rows "
        f"(rejected: {manifest['rejected_rows']}) from {manifest['source_csv']} "
        f"[md5={manifest['source_md5']}]"
    )
    print(
        f"Saved stratified split (seed={manifest['seed']}, "
        f"train={manifest['train_rows']}, test={manifest['test_rows']}, "
        f"shared_row_ids={manifest['leakage_checks']['shared_row_ids_count']}) "
        f"to {output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
