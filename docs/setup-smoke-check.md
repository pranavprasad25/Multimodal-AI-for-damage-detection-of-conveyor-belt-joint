# Issue #43 fresh-clone smoke check

The check ran against the issue #43 setup changes with `main` at `b4e73b6`. It passed again after merging `main` at `d3f0a2e`, in a fresh GitHub clone of `cd59a4c` with a new virtual environment and no data files initially present.

## Reproduce on macOS or Linux

Once these setup changes are on `main`, clone it into a new directory. For a feature branch, add `--branch` followed by the branch name to `git clone`.

```sh
git clone https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint.git sih-smoke
cd sih-smoke
python3.11 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m pip check
./.venv/bin/python scripts/check_setup.py
```

On Windows, use the [PowerShell setup commands](../README.md#getting-started). To verify the CSV, follow the [dataset setup instructions](../README.md#dataset-setup), then run `scripts/check_setup.py --check-data` with the same virtual environment Python.

## macOS clean-clone results

Tested on Apple Silicon with macOS 26.6.2 and Python 3.11.15.

| Check | Result |
| --- | --- |
| Install and `pip check` | Passed. Pip reported no broken requirements. |
| `scripts/check_setup.py` with no dataset | Passed. NumPy, pandas, scikit-learn, joblib, and OpenCV all imported. |
| Original Figshare CSV | Passed in the default sibling dataset folder, with a custom `CONVEYOR_DATA_DIR`, and with a direct `CONVEYOR_CSV_PATH` override. |
| Missing or modified CSV | Both returned a nonzero exit code and explained the problem. |
| Git ignore rules | The environment, raw CSV, processed paths, checkpoints, and outputs were ignored. `git status --porcelain` stayed empty. |

The first scikit-learn import took longer than subsequent runs on this machine. The Figshare download also failed to connect during the first attempt and succeeded on retry. The downloaded file matched the published checksum.

## Windows compatibility check

The Python 3.11 Windows x64 wheel resolver completed successfully. The PowerShell commands still need a native Windows run. To repeat the wheel check from the local virtual environment, run:

```sh
./.venv/bin/python -m pip install --dry-run --ignore-installed --only-binary=:all: --platform win_amd64 --python-version 3.11 --implementation cp --abi cp311 -r requirements.txt
```

## Belt photo crop check

In the fresh clone of `cd59a4c`, the two documented sample commands from [the belt crop guide](belt_crop.md) produced readable images at 460 × 220 and 320 × 160 pixels. After installing `pytest` separately, `python -m pytest tests/test_crop_belt_image.py -q` passed all 11 tests. The crop outputs and pytest cache were ignored by Git.

## Application commands awaiting a script

| Work | Status at `d3f0a2e` |
| --- | --- |
| [#42](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/42) CSV preprocessing and split | No application script on `main`. |
| [#44](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/44) Training and manual prediction | No application scripts on `main`. |
