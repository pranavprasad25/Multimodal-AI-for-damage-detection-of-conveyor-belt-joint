"""Small, artificial split fixtures for the checkpoint contract."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from scripts.prepare_sensor_data import FEATURE_COLUMNS, FEATURE_UNITS, LABEL_MAP, TARGET_COLUMN
from scripts.sensor_model import predict, predict_evidence, train


@pytest.fixture
def prepared(tmp_path):
    manifest = {"feature_columns": list(FEATURE_COLUMNS), "feature_units": FEATURE_UNITS,
                "target_column": TARGET_COLUMN, "label_map": LABEL_MAP, "source_md5": "fixture",
                "seed": 42, "test_size": 0.2}
    for split, offset in (("train", 0), ("test", 20)):
        records = []
        for i, label in enumerate(LABEL_MAP.values()):
            row_id = offset + i
            records.append([row_id, 1.0 + row_id, 50.0 + i, 200.0 + i, label])
        rows = pd.DataFrame(records, columns=["source_row_id", *FEATURE_COLUMNS, TARGET_COLUMN])
        rows.to_csv(tmp_path / f"{split}.csv", index=False)
        manifest[f"{split}_row_ids"] = rows["source_row_id"].tolist()
    (tmp_path / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


def test_checkpoint_fits_only_train_and_reloads_without_split_files(prepared, tmp_path):
    model = tmp_path / "checkpoints" / "sensor.joblib"
    metadata = train(prepared, model)
    bundle = joblib.load(model)
    pipeline = bundle["pipeline"]
    training = pd.read_csv(prepared / "train.csv")[list(FEATURE_COLUMNS)]
    np.testing.assert_allclose(pipeline.named_steps["standardscaler"].mean_, training.mean())
    assert metadata["evaluation"]["majority_class"]["correct"] == 1
    assert metadata["source_md5"] == "fixture"
    for path in prepared.glob("*.csv"):
        path.unlink()
    fresh = dict(zip(FEATURE_COLUMNS, [2.4, 51.6, 201.3]))
    example = pd.DataFrame([fresh])
    assert predict(model, fresh) == pipeline.predict(example)[0]
    evidence = predict_evidence(model, fresh)
    assert evidence["kind"] == "operating_state"
    assert evidence["state"] == predict(model, fresh)
    assert evidence["probabilities"] == pytest.approx(
        dict(zip(pipeline.classes_, pipeline.predict_proba(example)[0], strict=True))
    )


def test_stale_split_cannot_replace_checkpoint(prepared, tmp_path):
    model = tmp_path / "sensor.joblib"
    model.write_bytes(b"previous checkpoint")
    path = prepared / "train.csv"
    rows = pd.read_csv(path)
    rows.loc[0, "source_row_id"] = 99
    rows.to_csv(path, index=False)
    with pytest.raises(ValueError, match="frozen split"):
        train(prepared, model)
    assert model.read_bytes() == b"previous checkpoint"
