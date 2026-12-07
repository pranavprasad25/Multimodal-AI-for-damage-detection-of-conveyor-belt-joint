# Multimodal AI for damage detection of conveyor-belt joint

A Smart India Hackathon (SIH26008) project by Code Syndicate 6. The goal is to detect early signs of damage in conveyor-belt joints and help operators identify which joint needs inspection.

## Proposed approach

- Use a fixed camera to capture each joint as it passes the inspection point and detect visible cracks and tears.
- Record vibration, belt speed and position, and temperature. Compare readings with a healthy baseline calibrated on the bench conveyor.
- Match images and sensor readings from the same joint pass. Show the joint ID, evidence, and inspection alert on a local dashboard.

## Project status

The first milestone is a software-only sensor model that predicts an operating condition from fresh terminal input. The [project to-do list](TODO.md) tracks the full backlog and current assignments. The [roadmap](ROADMAP.md) summarizes the milestone goals.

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

Store datasets in a local folder **outside the Git clone**. Use the same relative paths on every machine and keep the original files intact.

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

## Fresh-clone smoke check

Clone the branch or revision containing this guide into a new directory, then follow the setup commands above in that clone. The expected result is `No broken requirements found.` from pip and a version line for each library from the setup check. Optionally place the original CSV locally and run `--check-data` to verify the dataset separately. The [smoke-check record](docs/setup-smoke-check.md) lists the commands verified and the checks waiting on teammate scripts.

## License

The project's original code and documentation are released under the MIT License. Third-party datasets, libraries, and model weights have their own terms. See [LICENSE](LICENSE).
