"""Run-grouped healthy-only vibration anomaly benchmark (T15).

Splits vibration recordings by ``run_id`` before creating sliding windows,
fits a healthy-only RMS threshold and an Isolation Forest on healthy training
runs, and evaluates false alarms on held-out healthy runs alongside faulty-run
detection.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_PATH = (
    REPO_ROOT.parent / "SIH26008-datasets" / "sensor" / "belt-drive-vibration" / "manifest.csv"
)
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "processed" / "vibration_benchmark_report.json"

FEATURE_NAMES: Tuple[str, ...] = ("rms", "peak_to_peak", "crest_factor", "std")
REQUIRED_MANIFEST_COLUMNS: Tuple[str, ...] = (
    "run_id",
    "label",
    "sampling_hz",
    "unit",
    "file_path",
)


def extract_window_features(
    signal: np.ndarray,
    window_samples: int = 1024,
    hop_samples: int = 512,
) -> pd.DataFrame:
    """Slice a 1-D vibration signal into fixed windows and compute features."""
    if window_samples <= 0 or hop_samples <= 0:
        raise ValueError("window_samples and hop_samples must be positive integers.")
    if signal.ndim != 1 or len(signal) < window_samples:
        raise ValueError(
            f"Signal length ({len(signal)}) must be >= window_samples ({window_samples})."
        )

    rows: List[Dict[str, float]] = []
    for start in range(0, len(signal) - window_samples + 1, hop_samples):
        segment = signal[start : start + window_samples]
        rms = float(np.sqrt(np.mean(np.square(segment))))
        peak_to_peak = float(np.max(segment) - np.min(segment))
        peak_abs = float(np.max(np.abs(segment)))
        crest_factor = float(peak_abs / rms) if rms > 0.0 else 0.0
        std = float(np.std(segment))
        rows.append(
            {
                "rms": rms,
                "peak_to_peak": peak_to_peak,
                "crest_factor": crest_factor,
                "std": std,
            }
        )
    return pd.DataFrame(rows, columns=list(FEATURE_NAMES))


def _load_signal(file_path: Path, value_column: int = 0) -> np.ndarray:
    """Load a numeric 1-D vibration channel from a CSV or whitespace text file."""
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"Vibration run file not found: {file_path}")
    first_line = ""
    with file_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip():
                first_line = line
                break
    sep = "," if "," in first_line else (";" if ";" in first_line else r"\s+")
    df = pd.read_csv(file_path, sep=sep, header=None)
    if not 0 <= value_column < df.shape[1]:
        raise ValueError(f"Cannot read column {value_column} from {file_path} ({df.shape[1]} columns).")
    series = pd.to_numeric(df.iloc[:, value_column], errors="coerce").dropna()
    if series.empty:
        raise ValueError(f"No finite numeric samples found in {file_path}")
    if not np.isfinite(series).all():
        raise ValueError(f"Non-finite vibration samples in {file_path}")
    return series.to_numpy(dtype=np.float64)


def run_benchmark(
    manifest_path: Path,
    window_samples: int = 1024,
    hop_samples: int = 512,
    healthy_label: str = "healthy",
    threshold_quantile: float = 0.99,
    contamination: float = 0.01,
    test_healthy_fraction: float = 0.3,
    seed: int = 42,
    value_column: int = 0,
    stratify_by_setting: bool = False,
) -> Dict[str, Any]:
    """Run the T15 run-grouped healthy-only threshold and Isolation Forest benchmark."""
    if not manifest_path.exists() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"Vibration manifest not found: {manifest_path}. "
            "See docs/vibration_anomaly_benchmark.md for T15 fallback and staging steps."
        )

    manifest_df = pd.read_csv(manifest_path)
    missing_cols = [c for c in REQUIRED_MANIFEST_COLUMNS if c not in manifest_df.columns]
    if missing_cols:
        raise ValueError(f"Manifest missing required columns: {missing_cols}")

    if manifest_df["run_id"].duplicated().any():
        raise ValueError("Manifest must contain exactly one row per unique run_id.")

    recording_paths = manifest_df["file_path"].map(lambda path: (manifest_path.parent / str(path)).resolve())
    if recording_paths.duplicated().any():
        raise ValueError("The same recording file appears under multiple run IDs.")

    healthy_runs = manifest_df[manifest_df["label"] == healthy_label].copy()
    faulty_runs = manifest_df[manifest_df["label"] != healthy_label].copy()
    if len(healthy_runs) < 2:
        raise ValueError("At least 2 healthy runs are required for train/held-out split.")

    stratify = None
    if stratify_by_setting:
        if "operating_setting" not in healthy_runs or healthy_runs["operating_setting"].isna().any():
            raise ValueError("Stratifying requires an operating_setting for each healthy run.")
        stratify = healthy_runs["operating_setting"]
    train_healthy_df, test_healthy_df = train_test_split(
        healthy_runs, test_size=test_healthy_fraction, random_state=seed, stratify=stratify
    )
    test_runs_df = pd.concat([test_healthy_df, faulty_runs], ignore_index=True)

    train_ids = set(train_healthy_df["run_id"].astype(str))
    test_ids = set(test_runs_df["run_id"].astype(str))
    if not train_ids.isdisjoint(test_ids):
        raise AssertionError("Run leakage detected between train and test splits.")

    def _window_runs(runs_subset: pd.DataFrame) -> pd.DataFrame:
        frames: List[pd.DataFrame] = []
        for row in runs_subset.to_dict(orient="records"):
            raw_path = Path(str(row["file_path"]))
            resolved = raw_path if raw_path.is_absolute() else (manifest_path.parent / raw_path)
            signal = _load_signal(resolved, value_column=value_column)
            feats = extract_window_features(
                signal, window_samples=window_samples, hop_samples=hop_samples
            )
            feats["run_id"] = str(row["run_id"])
            feats["label"] = str(row["label"])
            feats["operating_setting"] = row.get("operating_setting")
            feats["is_anomaly"] = str(row["label"]) != healthy_label
            frames.append(feats)
        return pd.concat(frames, ignore_index=True)

    train_windows = _window_runs(train_healthy_df)
    test_windows = _window_runs(test_runs_df)

    # 1. Healthy-only RMS threshold (frozen from training runs)
    rms_threshold = float(np.quantile(train_windows["rms"], threshold_quantile))
    test_windows["pred_threshold"] = test_windows["rms"] > rms_threshold

    # 2. Isolation Forest (fitted on healthy training runs only)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train_windows[list(FEATURE_NAMES)])
    x_test = scaler.transform(test_windows[list(FEATURE_NAMES)])

    iso_forest = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=seed,
    )
    iso_forest.fit(x_train)
    test_windows["pred_isolation_forest"] = iso_forest.predict(x_test) == -1

    def _summarize(windows: pd.DataFrame, pred_col: str) -> Dict[str, Any]:
        healthy_mask = ~windows["is_anomaly"]
        faulty_mask = windows["is_anomaly"]
        healthy_total = int(healthy_mask.sum())
        healthy_false_alarms = int(windows.loc[healthy_mask, pred_col].sum())
        faulty_total = int(faulty_mask.sum())
        faulty_detected = int(windows.loc[faulty_mask, pred_col].sum())
        run_flags = windows.groupby(["run_id", "label"])[pred_col].any().reset_index()
        counts_by_label = {
            str(label): {"runs": len(rows), "runs_with_flag": int(rows[pred_col].sum())}
            for label, rows in run_flags.groupby("label")
        }
        return {
            "held_out_healthy_windows": healthy_total,
            "held_out_healthy_false_alarms": healthy_false_alarms,
            "held_out_healthy_false_alarm_rate": (
                healthy_false_alarms / healthy_total if healthy_total else None
            ),
            "held_out_faulty_windows": faulty_total,
            "held_out_faulty_detected": faulty_detected,
            "held_out_faulty_detection_rate": (
                faulty_detected / faulty_total if faulty_total else None
            ),
            "held_out_runs_by_label": counts_by_label,
        }

    results = {}
    for name, pred_col in (("healthy_rms_threshold", "pred_threshold"), ("isolation_forest", "pred_isolation_forest")):
        results[name] = _summarize(test_windows, pred_col)
        results[name]["by_operating_setting"] = {
            str(setting): _summarize(windows, pred_col)
            for setting, windows in test_windows.groupby("operating_setting")
        }

    return {
        "manifest_path": str(manifest_path),
        "units": sorted(manifest_df["unit"].astype(str).unique().tolist()),
        "sampling_hz": sorted(manifest_df["sampling_hz"].dropna().astype(float).unique().tolist()),
        "unknown_sampling_hz_runs": int(manifest_df["sampling_hz"].isna().sum()),
        "value_column": value_column,
        "window_samples": window_samples,
        "hop_samples": hop_samples,
        "feature_names": list(FEATURE_NAMES),
        "run_split": {
            "train_healthy_run_ids": sorted(train_ids),
            "test_healthy_run_ids": sorted(test_healthy_df["run_id"].astype(str).tolist()),
            "test_faulty_run_ids": sorted(faulty_runs["run_id"].astype(str).tolist()),
            "shared_run_ids_count": len(train_ids.intersection(test_ids)),
        },
        "model_settings": {
            "threshold_quantile": threshold_quantile,
            "frozen_rms_threshold": rms_threshold,
            "isolation_forest_contamination": contamination,
            "isolation_forest_n_estimators": 100,
            "seed": seed,
            "stratify_by_setting": stratify_by_setting,
        },
        "results": results,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the vibration anomaly benchmark."""
    parser = argparse.ArgumentParser(
        description="Run the T15 run-grouped healthy-only vibration anomaly benchmark."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to the run-indexed vibration manifest CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to write the JSON benchmark report.",
    )
    parser.add_argument("--window-samples", type=int, default=1024)
    parser.add_argument("--hop-samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--value-column", type=int, default=0, help="Zero-based waveform column")
    parser.add_argument("--stratify-by-setting", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = run_benchmark(
            manifest_path=args.manifest,
            window_samples=args.window_samples,
            hop_samples=args.hop_samples,
            seed=args.seed,
            value_column=args.value_column,
            stratify_by_setting=args.stratify_by_setting,
        )
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved T15 vibration benchmark report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
