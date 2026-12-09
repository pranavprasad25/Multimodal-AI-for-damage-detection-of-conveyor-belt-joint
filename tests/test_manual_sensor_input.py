"""Exercise the actual predict CLI with an offline fixture or the sensor-v1.0.0 release."""

import hashlib
import io
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

from scripts.evaluate_sensor import RELEASE_SHA256
from scripts.prepare_sensor_data import LABEL_MAP, RAW_TARGET_COLUMN, RAW_TO_NORMALIZED_FEATURES, prepare_sensor_data
from scripts.sensor_model import main, train


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    release = os.environ.get("CONVEYOR_QA_CHECKPOINT")
    if release:
        path = Path(release)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == RELEASE_SHA256
        return path

    # Artificial labeled readings for offline CLI tests only.
    folder = tmp_path_factory.mktemp("qa-checkpoint")
    rows = [
        [2.4 + 0.4 * i + j / 100, 51 + 10 * i + j / 10, 210 + 22 * i + j, label]
        for i, label in enumerate(LABEL_MAP) for j in range(6)
    ]
    csv = folder / "fixture.csv"
    pd.DataFrame(rows, columns=[*RAW_TO_NORMALIZED_FEATURES, RAW_TARGET_COLUMN]).to_csv(csv, index=False)
    prepare_sensor_data(csv, folder)
    model = folder / "fixture.joblib"
    train(folder, model)
    return model


def flags(speed, temperature, current):
    # Deliberately supply the flags in a different order from the pipeline's columns.
    return [f"--motor-current-a={current}", f"--belt-speed-mps={speed}", f"--motor-temp-c={temperature}"]


@pytest.mark.parametrize("readings", [(3.87, 53.21, 241.34), (3.12, 87.63, 265.47)])
def test_both_cli_modes_match_direct_pipeline(checkpoint, readings, monkeypatch, capsys):
    frame = pd.DataFrame([readings], columns=["belt_speed_mps", "motor_temp_c", "motor_current_a"])
    expected = joblib.load(checkpoint)["pipeline"].predict(frame)[0]
    args = ["predict", "--model", str(checkpoint)]
    main([*args, *flags(*readings)])
    named = capsys.readouterr()
    assert named.out.strip() == f"Predicted operating state: {expected}"
    assert not named.err

    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(map(str, readings)) + "\n"))
    main(args)
    prompted = capsys.readouterr()
    assert prompted.out.startswith("Belt speed (m/s): Motor temperature (°C): Motor current (A): ")
    assert prompted.out.endswith(named.out)
    assert not prompted.err


@pytest.mark.parametrize(("args", "stdin", "error"), [
    (["--belt-speed-mps=3.87"], "", "Supply all three readings"),
    ([], "3.87\n53.21\n", "Motor current (A) is required"),
    ([], "\n", "Belt speed (m/s) requires a number"),
    (flags("fast", 53.21, 241.34), "", "Belt speed (m/s) requires a number"),
    (flags(3.87, "nan", 241.34), "", "Motor temperature (°C) requires a finite number"),
    (flags(3.87, 53.21, "inf"), "", "Motor current (A) requires a finite number"),
    (flags("-inf", 53.21, 241.34), "", "Belt speed (m/s) requires a finite number"),
    (flags(-1, 53.21, 241.34), "", "Belt speed (m/s) must be zero or greater"),
    (flags(3.87, 53.21, -1), "", "Motor current (A) must be zero or greater"),
])
def test_invalid_readings_stop_prediction(checkpoint, args, stdin, error, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    with pytest.raises(SystemExit) as exc:
        main(["predict", "--model", str(checkpoint), *args])
    output = capsys.readouterr()
    assert exc.value.code != 0
    assert error in output.err
    assert "Predicted operating state:" not in output.out


@pytest.mark.parametrize(("readings", "warnings"), [
    ((0.41, 53.21, 241.34), ["Belt speed (m/s)"]),
    ((53.21, 3.87, 241.34), ["Belt speed (m/s)", "Motor temperature (°C)"]),
])
def test_finite_extrapolation_warns_and_predicts(checkpoint, readings, warnings, capsys):
    main(["predict", "--model", str(checkpoint), *flags(*readings)])
    out = capsys.readouterr()
    assert out.out.startswith("Predicted operating state: ")
    assert len(out.err.splitlines()) == len(warnings)
    for field in warnings:
        assert f"{field} is outside the training range" in out.err


def test_swapped_checkpoint_columns_fail_before_prediction(checkpoint, tmp_path, capsys):
    bundle = joblib.load(checkpoint)
    features = bundle["metadata"]["features"]
    features[0], features[1] = features[1], features[0]
    mismatched = tmp_path / "wrong-order.joblib"
    joblib.dump(bundle, mismatched)
    with pytest.raises(SystemExit) as exc:
        main(["predict", "--model", str(mismatched), *flags(3.87, 53.21, 241.34)])
    output = capsys.readouterr()
    assert exc.value.code != 0
    assert "Checkpoint input order disagrees" in output.err
    assert "Predicted operating state:" not in output.out
