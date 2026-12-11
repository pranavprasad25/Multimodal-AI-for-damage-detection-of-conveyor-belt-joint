"""Train the operating-state baseline or predict from three new sensor readings."""

import argparse
import hashlib
import json
import math
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.prepare_sensor_data import (
    DEFAULT_OUTPUT_DIR, EXPECTED_MD5, FEATURE_COLUMNS, FEATURE_UNITS,
    LABEL_MAP, REPO_ROOT, TARGET_COLUMN,
)

DEFAULT_MODEL = REPO_ROOT / "checkpoints" / "sensor-v1.joblib"
READING_NAMES = {
    "belt_speed_mps": "Belt speed",
    "motor_temp_c": "Motor temperature",
    "motor_current_a": "Motor current",
}
FOREST_SETTINGS = dict(n_estimators=100, max_depth=5, min_samples_leaf=2, random_state=42)


def read_split(directory, split, manifest):
    path = directory / f"{split}.csv"
    rows = pd.read_csv(path)
    columns = ["source_row_id", *FEATURE_COLUMNS, TARGET_COLUMN]
    if list(rows.columns) != columns:
        raise ValueError(f"{path} must have the columns {columns} in this order.")
    ids = rows["source_row_id"]
    if not ids.is_unique or ids.tolist() != manifest[f"{split}_row_ids"]:
        raise ValueError(f"{path} row IDs do not match the frozen split.")
    if set(rows[TARGET_COLUMN]) != set(LABEL_MAP.values()):
        raise ValueError(f"{path} must contain the five documented operating states.")
    features = rows.loc[:, list(FEATURE_COLUMNS)].astype(float)
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError(f"{path} contains missing or non-finite sensor readings.")
    return features, rows[TARGET_COLUMN]


def train(directory, destination):
    manifest = json.loads((directory / "split_manifest.json").read_text(encoding="utf-8"))
    if (manifest["feature_columns"] != list(FEATURE_COLUMNS)
            or manifest["feature_units"] != FEATURE_UNITS
            or manifest["label_map"] != LABEL_MAP or manifest["target_column"] != TARGET_COLUMN):
        raise ValueError("The split manifest does not match the v1 feature and label contract.")
    if set(manifest["train_row_ids"]).intersection(manifest["test_row_ids"]):
        raise ValueError("The manifest shares row IDs between training and test splits.")
    x_train, y_train = read_split(directory, "train", manifest)
    x_test, y_test = read_split(directory, "test", manifest)

    pipeline = make_pipeline(StandardScaler(), RandomForestClassifier(**FOREST_SETTINGS))
    pipeline.fit(x_train, y_train)
    majority = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    evaluation = {}
    for name, estimator in (("random_forest", pipeline), ("majority_class", majority)):
        predictions = estimator.predict(x_test)
        evaluation[name] = {
            "correct": int((predictions == y_test).sum()),
            "accuracy": accuracy_score(y_test, predictions),
            "macro_f1": f1_score(y_test, predictions, average="macro", zero_division=0),
        }

    metadata = {
        "format_version": 1,
        "features": [{"name": col, "unit": FEATURE_UNITS[col], "min": float(x_train[col].min()),
                      "max": float(x_train[col].max())} for col in FEATURE_COLUMNS],
        "label_map": LABEL_MAP,
        "target": TARGET_COLUMN,
        "source_md5": manifest["source_md5"],
        "figshare_v1": manifest["source_md5"] == EXPECTED_MD5,
        "split_seed": manifest["seed"],
        "test_fraction": manifest["test_size"],
        "split_sha256": {f: hashlib.sha256((directory / f).read_bytes()).hexdigest()
                         for f in ("train.csv", "test.csv")},
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "forest_settings": FOREST_SETTINGS,
        "versions": {lib: version(lib) for lib in
                     ("scikit-learn", "numpy", "pandas", "scipy", "joblib")},
        "python": platform.python_version(),
        "evaluation": evaluation,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        joblib.dump({"pipeline": pipeline, "metadata": metadata}, temporary, compress=3)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return metadata


def _prediction_input(model_path, supplied):
    bundle = joblib.load(model_path)
    metadata = bundle["metadata"]
    if metadata["format_version"] != 1:
        raise ValueError("Unsupported checkpoint format. Use the v1 operating-state model.")
    features = metadata["features"]
    if [f["name"] for f in features] != list(bundle["pipeline"].feature_names_in_):
        raise ValueError("Checkpoint input order disagrees with the fitted pipeline.")
    readings = {}
    for feature in features:
        name, unit = feature["name"], feature["unit"]
        prompt = f"{READING_NAMES[name]} ({unit})"
        try:
            raw = supplied[name] if supplied else input(f"{prompt}: ")
        except EOFError:
            raise ValueError(f"{prompt} is required.") from None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{prompt} requires a number.") from None
        if not math.isfinite(value):
            raise ValueError(f"{prompt} requires a finite number.")
        if name in ("belt_speed_mps", "motor_current_a") and value < 0:
            raise ValueError(f"{prompt} must be zero or greater.")
        if not feature["min"] <= value <= feature["max"]:
            print(f"Warning: {prompt} is outside the training range "
                  f"[{feature['min']:g}, {feature['max']:g}].", file=sys.stderr)
        readings[name] = value
    return bundle["pipeline"], pd.DataFrame([readings])


def predict(model_path, supplied):
    pipeline, readings = _prediction_input(model_path, supplied)
    return pipeline.predict(readings)[0]


def predict_evidence(model_path, supplied):
    """Return v1 operating-state evidence without changing the manual CLI output."""
    pipeline, readings = _prediction_input(model_path, supplied)
    return {
        "kind": "operating_state",
        "state": str(pipeline.predict(readings)[0]),
        "probabilities": {
            str(label): float(probability)
            for label, probability in zip(
                pipeline.classes_, pipeline.predict_proba(readings)[0], strict=True
            )
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Fit and evaluate using the prepared split.")
    fit.add_argument("--data-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    fit.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    infer = commands.add_parser("predict", help="Enter readings or pass all three flags.")
    infer.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    for name in FEATURE_COLUMNS:
        infer.add_argument("--" + name.replace("_", "-"), help=f"{READING_NAMES[name]} ({FEATURE_UNITS[name]})")
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            metadata = train(args.data_dir, args.model)
            print(f"Saved {args.model} (train={metadata['train_rows']}, test={metadata['test_rows']})")
            print(json.dumps(metadata["evaluation"], indent=2))
        else:
            supplied = {name: getattr(args, name) for name in FEATURE_COLUMNS
                        if getattr(args, name) is not None}
            if supplied and len(supplied) != len(FEATURE_COLUMNS):
                parser.error("Supply all three readings or omit all three for interactive input.")
            print(f"Predicted operating state: {predict(args.model, supplied)}")
    except (OSError, ValueError, KeyError, EOFError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
