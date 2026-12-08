"""Evaluate the released sensor-v1.0.0 checkpoint on its original held-out rows."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, confusion_matrix

from scripts.prepare_sensor_data import DEFAULT_OUTPUT_DIR
from scripts.sensor_model import DEFAULT_MODEL, read_split

RELEASE_SHA256 = "09bcda75599b6d38a57159009b57123f3fc81fb45aad69583c56f79129564f3d"


def verify_split_file(path, expected_hash):
    # The release hashes Windows CSV bytes. pandas writes LF on Linux and macOS.
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest() != expected_hash:
        raise ValueError(f"{path.name} differs from the split used for sensor-v1.0.0.")


def score(actual, predicted, labels):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    report = classification_report(actual, predicted, labels=labels, output_dict=True, zero_division=0)
    normal = actual == "normal"
    false_alarms = int(np.count_nonzero(normal & (predicted != "normal")))
    normal_rows = int(normal.sum())
    return {
        "correct": int(np.count_nonzero(actual == predicted)),
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {label: report[label] for label in labels},
        "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).tolist(),
        "normal_false_alarms": {"count": false_alarms, "normal_rows": normal_rows,
                                "rate": false_alarms / normal_rows},
    }


def evaluate(model, data_dir):
    model_bytes = model.read_bytes()
    if hashlib.sha256(model_bytes).hexdigest() != RELEASE_SHA256:
        raise ValueError("Checkpoint SHA-256 mismatch. Download sensor-v1.0.0 from Releases.")
    bundle = joblib.load(io.BytesIO(model_bytes))
    meta = bundle["metadata"]
    manifest = json.loads((data_dir / "split_manifest.json").read_text(encoding="utf-8"))
    if manifest["source_md5"] != meta["source_md5"] or manifest["seed"] != meta["split_seed"]:
        raise ValueError("Source checksum or split seed differs from the released checkpoint.")
    for filename, digest in meta["split_sha256"].items():
        verify_split_file(data_dir / filename, digest)
    x_train, y_train = read_split(data_dir, "train", manifest)
    x_test, y_test = read_split(data_dir, "test", manifest)
    labels = bundle["pipeline"].classes_.tolist()
    predictions = bundle["pipeline"].predict(x_test)
    baseline = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    return {
        "checkpoint_sha256": RELEASE_SHA256,
        "source_md5": meta["source_md5"],
        "split_seed": meta["split_seed"],
        "split_sha256": meta["split_sha256"],
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "matrix_labels_actual_by_predicted": labels,
        "source_label_map": meta["label_map"],
        "random_forest": score(y_test, predictions, labels),
        "majority_baseline": score(y_test, baseline.predict(x_test), labels),
        "forest_errors": [
            {"source_row_id": row_id, "actual": actual, "predicted": predicted}
            for row_id, actual, predicted in zip(manifest["test_row_ids"], y_test, predictions, strict=True)
            if actual != predicted
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    try:
        result = evaluate(args.model, args.data_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
