"""Print aggregate diagnostics for the unchanged Figshare v1 sensor CSV."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.prepare_sensor_data import (
    EXPECTED_MD5,
    LABEL_MAP,
    RAW_TARGET_COLUMN,
    RAW_TO_NORMALIZED_FEATURES,
    resolve_input_csv_path,
)

MODEL_INPUTS = list(RAW_TO_NORMALIZED_FEATURES)
MEASUREMENTS = [*MODEL_INPUTS, "滚筒温度℃", "皮带张力MP"]


def summarize(rows):
    if list(rows.columns) != [*MEASUREMENTS, RAW_TARGET_COLUMN]:
        raise ValueError("Unexpected Figshare sensor CSV headers or column order.")

    columns = {}
    numeric = pd.DataFrame(index=rows.index)
    for name in MEASUREMENTS:
        values = rows[name].str.strip()
        blank = values.eq("")
        # Preserve the distinction between explicit NaN/infinity and invalid text.
        parsed = pd.to_numeric(values, errors="coerce")
        explicit_nan = values.str.lower().isin(["nan", "+nan", "-nan"])
        finite = np.isfinite(parsed)
        numeric[name] = parsed.where(finite)
        valid = parsed[finite]
        columns[name] = {
            "blank": int(blank.sum()),
            "nonnumeric": int((parsed.isna() & ~blank & ~explicit_nan).sum()),
            "nonfinite": int((np.isinf(parsed) | explicit_nan).sum()),
            "finite": len(valid),
            "min": float(valid.min()) if len(valid) else None,
            "max": float(valid.max()) if len(valid) else None,
        }

    labels = rows[RAW_TARGET_COLUMN].str.strip()
    counts = labels[labels.ne("")].value_counts().sort_index().to_dict()
    return {
        "headers": list(rows.columns),
        "rows": len(rows),
        "measurements": columns,
        "label_counts": counts,
        "blank_labels": int(labels.eq("").sum()),
        "unknown_labels": sorted(set(counts) - set(LABEL_MAP)),
        "duplicates_beyond_first": {
            "whole_raw_row": int(rows.duplicated().sum()),
            "five_measurements": int(numeric.dropna().duplicated().sum()),
            "three_model_inputs": int(numeric[MODEL_INPUTS].dropna().duplicated().sum()),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Override the project's usual sensor CSV path.")
    args = parser.parse_args()
    try:
        data = resolve_input_csv_path(args.input).read_bytes()
        digest = hashlib.md5(data).hexdigest()
        if digest != EXPECTED_MD5:
            raise ValueError(f"Expected Figshare v1 MD5 {EXPECTED_MD5}, got {digest}.")
        rows = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, skip_blank_lines=False)
        result = summarize(rows)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Audit failed: {error}\n")
    print(json.dumps({"source_md5": digest, "bytes": len(data), **result}, indent=2))


if __name__ == "__main__":
    main()
