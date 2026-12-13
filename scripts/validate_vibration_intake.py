"""Validate a run-grouped vibration intake manifest before T15 benchmarking."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_PATH = (
    REPO_ROOT.parent / "SIH26008-datasets" / "sensor" / "belt-drive-vibration" / "manifest.csv"
)

REQUIRED_COLUMNS: Tuple[str, ...] = (
    "run_id",
    "label",
    "sampling_hz",
    "unit",
    "operating_setting",
    "file_path",
)


def compute_sha256(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_numeric_sample_count(file_path: Path, value_column: int = 0) -> int:
    """Return count of finite numeric samples in a recording file."""
    first_line = ""
    with file_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip():
                first_line = line
                break
    if not first_line:
        return 0
    sep = "," if "," in first_line else (";" if ";" in first_line else r"\s+")
    df = pd.read_csv(file_path, sep=sep, header=None)
    if not 0 <= value_column < df.shape[1]:
        raise ValueError(
            f"Recording {file_path} has {df.shape[1]} column(s); cannot read column {value_column}."
        )
    series = pd.to_numeric(df.iloc[:, value_column], errors="coerce").dropna()
    return int(np.isfinite(series).sum())


def validate_intake_manifest(
    manifest_path: Path,
    healthy_label: str = "healthy",
    min_samples: int = 1,
    value_column: int = 0,
    allow_unknown_sampling_hz: bool = False,
) -> Dict[str, Any]:
    """Validate a vibration intake manifest and its referenced recording files.

    Raises:
        FileNotFoundError: If ``manifest_path`` or a referenced recording is missing.
        ValueError: If schema, types, checksums, or run-split prerequisites fail.
    """
    if not manifest_path.exists() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"Vibration intake manifest not found: {manifest_path}. "
            "See docs/vibration_intake.md for staging and fixture validation."
        )

    df = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Manifest missing required column(s): {missing_cols}. "
            f"Found columns: {list(df.columns)}"
        )
    if df.empty:
        raise ValueError("Manifest contains 0 rows.")

    seen_run_ids: set[str] = set()
    errors: List[str] = []
    runs_summary: List[Dict[str, Any]] = []
    has_machine_id_col = "machine_id" in df.columns
    has_sha256_col = "sha256" in df.columns

    for idx, row in enumerate(df.to_dict(orient="records")):
        row_num = idx + 1
        run_id = row["run_id"].strip()
        label = row["label"].strip()
        unit = row["unit"].strip()
        operating_setting = row["operating_setting"].strip()
        raw_path = row["file_path"].strip()
        machine_id = row.get("machine_id", "").strip() if has_machine_id_col else ""
        expected_sha256 = row.get("sha256", "").strip().lower() if has_sha256_col else ""

        for field_name, field_val in (
            ("run_id", run_id),
            ("label", label),
            ("unit", unit),
            ("operating_setting", operating_setting),
            ("file_path", raw_path),
        ):
            if not field_val:
                errors.append(f"Row {row_num}: blank '{field_name}'.")

        if run_id:
            if run_id in seen_run_ids:
                errors.append(f"Row {row_num}: duplicate run_id '{run_id}'.")
            seen_run_ids.add(run_id)

        sampling_hz = None
        sampling_text = row["sampling_hz"].strip()
        if sampling_text or not allow_unknown_sampling_hz:
            try:
                sampling_hz = float(sampling_text)
                if not math.isfinite(sampling_hz) or sampling_hz <= 0.0:
                    raise ValueError
            except ValueError:
                errors.append(
                    f"Row {row_num}: invalid sampling_hz '{sampling_text}' (must be > 0)."
                )

        if not raw_path:
            continue

        candidate = Path(raw_path)
        resolved = candidate if candidate.is_absolute() else (manifest_path.parent / candidate)
        if not resolved.exists() or not resolved.is_file():
            errors.append(f"Row {row_num}: recording file not found: {resolved}")
            continue

        actual_sha256 = compute_sha256(resolved)
        if expected_sha256 and actual_sha256 != expected_sha256:
            errors.append(
                f"Row {row_num}: sha256 mismatch for {resolved} "
                f"(expected {expected_sha256}, got {actual_sha256})."
            )

        try:
            sample_count = _load_numeric_sample_count(resolved, value_column=value_column)
        except ValueError as exc:
            errors.append(f"Row {row_num}: {exc}")
            sample_count = 0

        if sample_count < min_samples:
            errors.append(
                f"Row {row_num}: recording {resolved} has {sample_count} valid sample(s) "
                f"(minimum required: {min_samples})."
            )

        runs_summary.append(
            {
                "run_id": run_id,
                "machine_id": machine_id or None,
                "label": label,
                "sampling_hz": sampling_hz,
                "unit": unit,
                "operating_setting": operating_setting,
                "sample_count": sample_count,
                "sha256": actual_sha256,
            }
        )

    if errors:
        raise ValueError("Malformed vibration intake manifest:\n- " + "\n- ".join(errors))

    healthy_count = sum(1 for r in runs_summary if r["label"] == healthy_label)
    if healthy_count < 2:
        raise ValueError(
            f"At least 2 '{healthy_label}' runs are required for train/held-out split; "
            f"found {healthy_count}."
        )

    return {
        "manifest_path": str(manifest_path),
        "total_runs": len(runs_summary),
        "healthy_runs": healthy_count,
        "non_healthy_runs": len(runs_summary) - healthy_count,
        "units": sorted({r["unit"] for r in runs_summary}),
        "sampling_hz": sorted({r["sampling_hz"] for r in runs_summary if r["sampling_hz"] is not None}),
        "unknown_sampling_hz_runs": sum(r["sampling_hz"] is None for r in runs_summary),
        "has_machine_ids": any(r["machine_id"] is not None for r in runs_summary),
        "runs": runs_summary,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for vibration intake validation."""
    parser = argparse.ArgumentParser(
        description="Validate a run-grouped vibration intake manifest."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to the vibration intake manifest CSV.",
    )
    parser.add_argument("--healthy-label", default="healthy")
    parser.add_argument("--min-samples", type=int, default=1)
    parser.add_argument("--value-column", type=int, default=0)
    parser.add_argument("--allow-unknown-sampling-hz", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summary = validate_intake_manifest(
            manifest_path=args.manifest,
            healthy_label=args.healthy_label,
            min_samples=args.min_samples,
            value_column=args.value_column,
            allow_unknown_sampling_hz=args.allow_unknown_sampling_hz,
        )
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(
        f"Validated {summary['total_runs']} runs "
        f"(healthy={summary['healthy_runs']}, non_healthy={summary['non_healthy_runs']}, "
        f"units={summary['units']}, sampling_hz={summary['sampling_hz']})"
    )
    if summary["unknown_sampling_hz_runs"]:
        print(f"Sampling frequency unknown for {summary['unknown_sampling_hz_runs']} runs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
