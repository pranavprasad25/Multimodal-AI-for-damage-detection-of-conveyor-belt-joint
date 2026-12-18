# Multimodal AI for damage detection of conveyor-belt joint

A Smart India Hackathon (SIH26008) project by Code Syndicate 6. The goal is to detect early signs of damage in conveyor-belt joints and help operators identify which joint needs inspection.

## Proposed approach

- Use a fixed camera to capture each joint as it passes the inspection point and detect visible cracks and tears.
- Record vibration, belt speed and position, and temperature. Compare readings with a healthy baseline calibrated on the bench conveyor.
- Match images and sensor readings from the same joint pass. Show the joint ID, evidence, and inspection alert on a local dashboard.

## Project status

The sensor model classifies the current operating state. The local dashboard can replay saved inspections and show the evidence behind an alert. The [clean-checkout recovery checklist](docs/dashboard_recovery.md) covers the offline demo. The [capture plan and recording sheet](docs/bench_capture_plan.md) are ready for lab review. Physical validation, a reliable crack detector and measured paired performance are still pending. See the [project tasks](TODO.md) and [roadmap](ROADMAP.md).

## Getting started

Use Python 3.11 and run the commands from the repository root. On Windows, open PowerShell and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/check_setup.py
```

On macOS or Linux, use `python3.11 -m venv .venv`, then replace `.\.venv\Scripts\python.exe` with `./.venv/bin/python` in the remaining commands. The check prints the installed versions of the sprint libraries. It runs without the CSV.

## Dataset setup

Store datasets in a local folder **outside the Git clone**. Use the same relative paths on every machine and keep the original files intact. See [the dataset source & sharing terms inventory](docs/dataset_sources.md) for versions, licenses, published checksums, and download blockers.

| Dataset | Download | Place it here |
| --- | --- | --- |
| Coal-mine conveyor sensor CSV | [Download dataset.csv](https://ndownloader.figshare.com/files/35203396) · [Figshare record](https://figshare.com/articles/figure/dataset_csv/19804159) | `sensor/coal-mine-conveyor/dataset.csv` |
| BeltCrack image dataset | [ScienceDB archives](https://www.scidb.cn/en/detail?dataSetId=46e3906e446f4d7bb7e200b72fc4ca98#p2) · [Authors' extraction instructions](https://github.com/UESTC-nnLab/BeltCrack#download) | Extract a complete subset under `vision/beltcrack/` and preserve its image and annotation folders. |
| CBCD images for checking the OpenCV loader (optional) | [Authors' OSF files](https://osf.io/vm3wt/?view_only=95c5e9423b5a413dbff6931a92ce2195) · [CBCD paper](https://doi.org/10.1371/journal.pone.0284788) | `vision/cbcd-sample/` |

```text
SIH26008-datasets/
├── sensor/
│   └── coal-mine-conveyor/
│       └── dataset.csv
└── vision/
    ├── beltcrack/           # Extracted BeltCrack images and annotations
    └── cbcd-sample/         # Optional images and matching label files
```

Start with the coal-mine CSV for the sensor baseline. The first model uses belt speed (m/s), motor temperature (°C), and motor current (A). The CSV has operating-state labels and lacks vibration readings. Use BeltCrack to train the crack detector. Keep the image and sensor datasets separate because they come from different experiments.

### Pass your local dataset path

The setup check looks for `../SIH26008-datasets/sensor/coal-mine-conveyor/dataset.csv` relative to the repository root. If your dataset folder is elsewhere, set `CONVEYOR_DATA_DIR` in the terminal where you run the check. This is also the dataset path convention for the planned preprocessing and training scripts.

**Windows PowerShell**

```powershell
$env:CONVEYOR_DATA_DIR = "$env:USERPROFILE\Downloads\SIH26008-datasets"
Test-Path -LiteralPath (Join-Path $env:CONVEYOR_DATA_DIR 'sensor/coal-mine-conveyor/dataset.csv')
```

**macOS or Linux**

```bash
export CONVEYOR_DATA_DIR="/path/to/SIH26008-datasets"
ls "$CONVEYOR_DATA_DIR/sensor/coal-mine-conveyor/dataset.csv"
```

Replace the example path with your dataset folder. Commit source notes, preparation scripts, and split manifests. Keep CSVs, raw images, annotations, and downloaded archives in local or shared dataset storage.

To verify the original file, run `scripts/check_setup.py --check-data` with the virtual environment Python. It checks the file against the [Figshare version 1](https://doi.org/10.6084/m9.figshare.19804159.v1) MD5 checksum `73e76d398eed7383bc34a7ca2f32b17b`. Set `CONVEYOR_CSV_PATH` to a specific file if you need to override both the default and `CONVEYOR_DATA_DIR` for this check. Relative overrides resolve from the repository root.

Use `data/processed/` for generated tables and split files and `checkpoints/` for fitted models and weights. Git ignores both directories.

## Predict an operating state

The [sensor-v1.0.0 prediction contract](docs/contracts/sensor-v1.0.0.json) specifies the release's inputs, units, warnings, and output labels.

Run these commands from the repository root with the Python 3.11 environment from Getting started activated. In PowerShell, you can also replace `python` with `.\.venv\Scripts\python.exe`.

1. Download the team's [sensor-v1.joblib checkpoint](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/releases/download/sensor-v1.0.0/sensor-v1.joblib) into `checkpoints/`, or train it with the commands below. Only load trusted joblib files. The published file's SHA-256 is `09bcda75599b6d38a57159009b57123f3fc81fb45aad69583c56f79129564f3d`.
2. Run `python -m scripts.sensor_model predict`. Enter belt speed in m/s, motor temperature in °C, and motor current in A when prompted. Once the checkpoint is present, prediction works offline without the CSV.

For a non-interactive prediction, supply all three named readings together.

```bash
python -m scripts.sensor_model predict --belt-speed-mps 3.87 --motor-temp-c 53.21 --motor-current-a 241.34
```

The CLI prints one of `normal`, `slip`, `misalignment`, `high_temperature`, or `belt_break`. It flags readings outside the training ranges. A small prototype belt will need its own validation before these industrial-data predictions can guide inspections.

See the [manual-input QA record](docs/manual_input_qa.md) for verified examples, invalid-input behavior, and commands to repeat the checks with the release checkpoint.

### Reproduce the checkpoint and evaluation

Set your local dataset path as described above, then run these commands in order.

```bash
python scripts/prepare_sensor_data.py --verify-checksum
python -m scripts.sensor_model train
python -m scripts.sensor_model predict
```

Training reads `train.csv`, `test.csv`, and `split_manifest.json` from `data/processed/`. Use `train --data-dir PATH` to select another prepared directory and `--model PATH` with either command to select a checkpoint file. Training fits a standard scaler and a 100-tree Random Forest on the training rows only, with maximum depth 5, minimum leaf size 2, seed 42, and no hyperparameter search. It writes the fitted pipeline, feature order, units, label map, training ranges, versions, split provenance, and evaluation together in `checkpoints/sensor-v1.joblib`.

| Model | Correct on the 30 held-out rows | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Random Forest | 29 | 96.7% | 0.966 |
| Majority-class baseline | 6 | 20.0% | 0.067 |

Run `python -m scripts.evaluate_sensor` with the released checkpoint and prepared split to reproduce the per-class results and inspect the missed misalignment case. [Frozen-holdout report](docs/sensor_v1_evaluation.md)

Both models used the same 120 training rows and 30 stratified test rows, with six test examples per class. The source has no timestamps, run IDs, or labeled lead-up to splice rupture. This result measures classification of the recorded operating states. Early warning and transfer to a new belt remain unvalidated. See the [input and split specification](docs/sensor_preprocessing.md) and [Kejun Shen's source CSV, Figshare v1](https://doi.org/10.6084/m9.figshare.19804159.v1).

## Predict cracks from a belt photo

With a trained single-class checkpoint, use the [photo prediction command](docs/photo_to_crack.md) to save crack boxes and an optional annotated image. See the [BeltCrack training run guide](docs/beltcrack_run_record.md) for the dataset and checkpoint requirements.

## Inspect a saved evidence event

Use the [evidence contract and inspection guide](docs/inspection_fusion.md) to run the rules on a synthetic or recorded evidence event. The guide includes a fixture and explains how the output handles missing and stale inputs.

## Replay and save inspection events

Use the [offline replay guide](docs/inspection_replay.md) to combine saved sensor and camera results, inspect decisions, and store ordered events locally.

Open the [operator dashboard demo](docs/local_inspection_api.md#operator-dashboard-demo) to replay the bundled synthetic run and inspect the saved alerts and evidence in a browser.

## Fresh-clone smoke check

Clone the branch or revision containing this guide into a new directory, then follow the setup commands above in that clone. The expected result is `No broken requirements found.` from pip and a version line for each library from the setup check. Optionally place the original CSV locally and run `--check-data` to verify the dataset separately. The [smoke-check record](docs/setup-smoke-check.md) lists the commands verified and the checks waiting on teammate scripts.

## License

The project's original code and documentation are released under the MIT License. Third-party datasets, libraries, and model weights have their own terms. See [LICENSE](LICENSE).
