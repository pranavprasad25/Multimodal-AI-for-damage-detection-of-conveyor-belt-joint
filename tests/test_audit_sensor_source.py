import pandas as pd

from scripts.audit_sensor_source import MEASUREMENTS, RAW_TARGET_COLUMN, summarize


def test_counts_bad_values_and_checks_each_duplicate_definition():
    columns = [*MEASUREMENTS, RAW_TARGET_COLUMN]
    rows = pd.DataFrame([
        ["1", "50", "200", "60", "20", "正常"],
        ["1", "50", "200", "60", "20", "正常"],
        ["1.0", "50", "200", "60", "20", "打滑"],
        ["1", "50", "200", "61", "20", "正常"],
        [" ", "NaN", "-inf", "bad", "20", ""],
    ], columns=columns)
    result = summarize(rows)
    speed, temperature, current, drum, _ = MEASUREMENTS
    assert result["duplicates_beyond_first"] == {
        "whole_raw_row": 1, "five_measurements": 2, "three_model_inputs": 3,
    }
    assert result["measurements"][speed]["blank"] == 1
    assert result["measurements"][temperature]["nonfinite"] == 1
    assert result["measurements"][current]["nonfinite"] == 1
    assert result["measurements"][drum]["nonnumeric"] == 1
    assert result["measurements"][drum]["max"] == 61
    assert result["blank_labels"] == 1
    assert result["label_counts"] == {"正常": 3, "打滑": 1}
