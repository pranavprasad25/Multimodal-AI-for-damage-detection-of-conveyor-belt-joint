"""Prepare and calibrate the healthy bench vibration baseline (T37 / #110).

Validates a versioned bench run manifest, enforces disjoint per-condition
``fit``, ``tune``, and ``holdout`` healthy runs, calibrates alert thresholds on
``tune`` runs, reports held-out healthy false-alert counts per condition, and
flags operating settings outside calibration coverage.
"""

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

from scripts.benchmark_vibration_anomaly import extract_window_features

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1
DEFAULT_MANIFEST_PATH = (
    REPO_ROOT.parent / "SIH26008-datasets" / "sensor" / "bench-healthy" / "manifest.csv"
)
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "processed" / "bench_baseline_calibration.json"

REQUIRED_COLUMNS: Tuple[str, ...] = (
    "run_id",
    "origin",
    "rig_id",
    "sensor_mounting",
    "units",
    "speed_rpm",
    "load_kg",
    "operating_setting",
    "label",
    "recording_quality",
    "split_role",
    "sampling_hz",
    "file_path",
)
VALID_ORIGINS = frozenset({"synthetic", "recorded"})
VALID_ROLES = frozenset({"fit", "tune", "holdout"})
VALID_QUALITIES = frozenset({"valid", "degraded", "invalid"})


def _compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_channel(file_path: Path, value_column: int = 0) -> np.ndarray:
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"Bench recording not found: {file_path}")
    first_line = ""
    with file_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip():
                first_line = line
                break
    sep = "," if "," in first_line else (";" if ";" in first_line else r"\s+")
    df = pd.read_csv(file_path, sep=sep, header=None)
    if not 0 <= value_column < df.shape[1]:
        raise ValueError(f"Cannot read column {value_column} from {file_path}.")
    series = pd.to_numeric(df.iloc[:, value_column], errors="coerce").dropna()
    if series.empty or not np.isfinite(series).all():
        raise ValueError(f"No finite numeric samples found in {file_path}.")
    return series.to_numpy(dtype=np.float64)


def check_setting_coverage(
    calibrated_settings: Sequence[str],
    query_setting: str,
) -> Dict[str, Any]:
    """Check whether an operating setting is covered by the calibrated baseline."""
    covered = query_setting in set(calibrated_settings)
    return {
        "operating_setting": query_setting,
        "in_coverage": covered,
        "status": "covered" if covered else "outside_calibration_coverage",
    }


def calibrate_bench_baseline(
    manifest_path: Path,
    window_samples: int = 64,
    hop_samples: int = 32,
    tune_quantile: float = 0.99,
    value_column: int = 0,
    query_settings: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Validate bench runs, fit on ``fit``, tune on ``tune``, and evaluate ``holdout``."""
    if not manifest_path.exists() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"Bench manifest not found: {manifest_path}. "
            "See docs/bench_healthy_baseline.md for T37 staging and fixture commands."
        )

    df = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Bench manifest missing required columns: {missing_cols}")
    if df.empty:
        raise ValueError("Bench manifest contains 0 rows.")

    for col in (
        "run_id",
        "origin",
        "rig_id",
        "sensor_mounting",
        "units",
        "operating_setting",
        "file_path",
    ):
        df[col] = df[col].str.strip()
        if (df[col] == "").any():
            bad_rows = [int(i) + 1 for i in df.index[df[col] == ""][:5]]
            raise ValueError(f"Blank '{col}' value(s) at row(s): {bad_rows}.")

    if df["run_id"].duplicated().any():
        raise ValueError("Bench manifest contains duplicate run_id entries.")

    resolved_paths = df["file_path"].map(lambda p: (manifest_path.parent / p).resolve())
    if resolved_paths.duplicated().any():
        raise ValueError("Bench manifest reuses the same recording file across multiple runs.")

    origins = set(df["origin"])
    if not origins.issubset(VALID_ORIGINS) or len(origins) != 1:
        raise ValueError(
            f"Bench manifest must have a single valid origin in {sorted(VALID_ORIGINS)}; got {sorted(origins)}."
        )
    origin = next(iter(origins))

    has_sha = "sha256" in df.columns
    parsed_speeds: List[float] = []
    parsed_loads: List[float] = []
    parsed_rates: List[float] = []
    for idx, row in enumerate(df.to_dict(orient="records")):
        row_num = idx + 1
        role = row["split_role"].strip()
        qual = row["recording_quality"].strip()
        if role not in VALID_ROLES:
            raise ValueError(f"Row {row_num}: invalid split_role {role!r}; expected {sorted(VALID_ROLES)}.")
        if qual not in VALID_QUALITIES:
            raise ValueError(
                f"Row {row_num}: invalid recording_quality {qual!r}; expected {sorted(VALID_QUALITIES)}."
            )
        if qual != "valid":
            raise ValueError(
                f"Row {row_num} ({row['run_id']}): recording_quality is {qual!r}; only 'valid' healthy runs may enter calibration."
            )
        if row["label"].strip() != "healthy":
            raise ValueError(
                f"Row {row_num} ({row['run_id']}): expected label 'healthy', got {row['label']!r}."
            )
        try:
            speed = float(row["speed_rpm"].strip())
            if not math.isfinite(speed) or speed < 0.0:
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"Row {row_num}: invalid speed_rpm {row['speed_rpm']!r}.") from exc
        try:
            load = float(row["load_kg"].strip())
            if not math.isfinite(load) or load < 0.0:
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"Row {row_num}: invalid load_kg {row['load_kg']!r}.") from exc
        try:
            hz = float(row["sampling_hz"].strip())
            if not math.isfinite(hz) or hz <= 0:
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"Row {row_num}: invalid sampling_hz {row['sampling_hz']!r}.") from exc

        parsed_speeds.append(speed)
        parsed_loads.append(load)
        parsed_rates.append(hz)

        fpath = manifest_path.parent / row["file_path"]
        if not fpath.exists():
            raise FileNotFoundError(f"Row {row_num}: recording file not found: {fpath}")
        if has_sha and row["sha256"].strip():
            actual_sha = _compute_sha256(fpath)
            if actual_sha != row["sha256"].strip().lower():
                raise ValueError(f"Row {row_num}: sha256 mismatch for {fpath}.")

    df["speed_rpm_num"] = parsed_speeds
    df["load_kg_num"] = parsed_loads
    df["sampling_hz_num"] = parsed_rates

    # Enforce global unit, rig, sensor mounting, and sample-rate consistency
    for field_name in ("units", "rig_id", "sensor_mounting"):
        unique_vals = sorted(df[field_name].unique().tolist())
        if len(unique_vals) > 1:
            raise ValueError(
                f"Incompatible {field_name} values across calibration manifest: {unique_vals}."
            )
    unique_rates = sorted(df["sampling_hz_num"].unique().tolist())
    if len(unique_rates) > 1:
        raise ValueError(
            f"Incompatible sampling_hz values across calibration manifest: {unique_rates}."
        )

    # Enforce consistency of speed and load within each operating_setting
    for cond, group in df.groupby("operating_setting"):
        cond_speeds = sorted(group["speed_rpm_num"].unique().tolist())
        cond_loads = sorted(group["load_kg_num"].unique().tolist())
        if len(cond_speeds) > 1:
            raise ValueError(
                f"Inconsistent speed_rpm values within operating_setting '{cond}': {cond_speeds}."
            )
        if len(cond_loads) > 1:
            raise ValueError(
                f"Inconsistent load_kg values within operating_setting '{cond}': {cond_loads}."
            )

    # Verify per-condition fit / tune / holdout coverage and disjointness
    fit_ids = set(df.loc[df["split_role"] == "fit", "run_id"])
    tune_ids = set(df.loc[df["split_role"] == "tune", "run_id"])
    holdout_ids = set(df.loc[df["split_role"] == "holdout", "run_id"])
    if not (fit_ids.isdisjoint(tune_ids) and fit_ids.isdisjoint(holdout_ids) and tune_ids.isdisjoint(holdout_ids)):
        raise AssertionError("Split roles fit, tune, and holdout must be strictly disjoint.")

    conditions = sorted(df["operating_setting"].unique().tolist())
    for cond in conditions:
        cond_roles = set(df.loc[df["operating_setting"] == cond, "split_role"])
        missing_roles = sorted(VALID_ROLES - cond_roles)
        if missing_roles:
            raise ValueError(
                f"Condition '{cond}' is missing required healthy split role(s): {missing_roles}."
            )

    def _window_role(role_name: str) -> pd.DataFrame:
        frames: List[pd.DataFrame] = []
        sub = df[df["split_role"] == role_name]
        for row in sub.to_dict(orient="records"):
            fpath = manifest_path.parent / row["file_path"].strip()
            sig = _load_channel(fpath, value_column=value_column)
            feats = extract_window_features(sig, window_samples=window_samples, hop_samples=hop_samples)
            feats["run_id"] = row["run_id"]
            feats["operating_setting"] = row["operating_setting"]
            frames.append(feats)
        return pd.concat(frames, ignore_index=True)

    fit_windows = _window_role("fit")
    tune_windows = _window_role("tune")
    holdout_windows = _window_role("holdout")

    fit_mean_rms = float(fit_windows["rms"].mean())
    fit_std_rms = float(fit_windows["rms"].std(ddof=0))
    # Alert threshold selected on separate tune runs (never fit or holdout)
    alert_rms_threshold = float(np.quantile(tune_windows["rms"], tune_quantile))

    holdout_windows["false_alert"] = holdout_windows["rms"] > alert_rms_threshold
    per_condition: Dict[str, Any] = {}
    for cond in conditions:
        c_win = holdout_windows[holdout_windows["operating_setting"] == cond]
        run_flags = c_win.groupby("run_id")["false_alert"].any()
        per_condition[cond] = {
            "fit_runs": int((df["operating_setting"] == cond).logical_and(df["split_role"] == "fit").sum())
            if hasattr(pd.Series, "logical_and")
            else int(((df["operating_setting"] == cond) & (df["split_role"] == "fit")).sum()),
            "tune_runs": int(((df["operating_setting"] == cond) & (df["split_role"] == "tune")).sum()),
            "holdout_healthy_runs": int(len(run_flags)),
            "holdout_healthy_false_alert_runs": int(run_flags.sum()),
            "holdout_healthy_windows": int(len(c_win)),
            "holdout_healthy_false_alert_windows": int(c_win["false_alert"].sum()),
        }

    coverage_checks = [
        check_setting_coverage(conditions, q) for q in (query_settings or [])
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "origin": origin,
        "is_measured_bench_data": origin == "recorded",
        "manifest_path": str(manifest_path),
        "rig_ids": sorted(df["rig_id"].unique().tolist()),
        "sensor_mountings": sorted(df["sensor_mounting"].unique().tolist()),
        "units": sorted(df["units"].unique().tolist()),
        "sampling_hz": sorted(df["sampling_hz"].astype(float).unique().tolist()),
        "calibrated_conditions": conditions,
        "split_counts": {
            "fit_runs": len(fit_ids),
            "tune_runs": len(tune_ids),
            "holdout_runs": len(holdout_ids),
        },
        "calibration": {
            "window_samples": window_samples,
            "hop_samples": hop_samples,
            "tune_quantile": tune_quantile,
            "fit_mean_rms": fit_mean_rms,
            "fit_std_rms": fit_std_rms,
            "alert_rms_threshold": alert_rms_threshold,
        },
        "holdout_false_alerts_by_condition": per_condition,
        "coverage_checks": coverage_checks,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for bench healthy baseline calibration."""
    parser = argparse.ArgumentParser(
        description="Validate a bench healthy manifest and calibrate alert thresholds."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--window-samples", type=int, default=64)
    parser.add_argument("--hop-samples", type=int, default=32)
    parser.add_argument("--tune-quantile", type=float, default=0.99)
    parser.add_argument("--value-column", type=int, default=0)
    parser.add_argument(
        "--check-setting",
        action="append",
        default=[],
        help="Optional operating setting to check against calibration coverage.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = calibrate_bench_baseline(
            manifest_path=args.manifest,
            window_samples=args.window_samples,
            hop_samples=args.hop_samples,
            tune_quantile=args.tune_quantile,
            value_column=args.value_column,
            query_settings=args.check_setting,
        )
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Calibrated {report['origin']} bench baseline across {len(report['calibrated_conditions'])} condition(s); "
        f"threshold={report['calibration']['alert_rms_threshold']:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
