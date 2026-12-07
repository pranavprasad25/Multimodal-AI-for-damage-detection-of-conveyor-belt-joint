# Multimodal AI for damage detection of conveyor-belt joint

A Smart India Hackathon (SIH26008) project by Code Syndicate 6. The goal is to detect early signs of damage in conveyor-belt joints and help operators identify which joint needs inspection.

## Proposed approach

- Use a fixed camera to capture each joint as it passes the inspection point and detect visible cracks and tears.
- Record vibration, belt speed and position, and temperature. Compare readings with a healthy baseline calibrated on the bench conveyor.
- Match images and sensor readings from the same joint pass. Show the joint ID, evidence, and inspection alert on a local dashboard.

## Project status

The first milestone is a software-only sensor model that predicts an operating condition from fresh terminal input. The [project to-do list](TODO.md) tracks the full backlog and current assignments. The [roadmap](ROADMAP.md) summarizes the milestone goals.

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

Set `CONVEYOR_DATA_DIR` to the dataset folder on your computer. This is the dataset path convention for the planned preprocessing and training scripts. Set it in the same terminal where you run the scripts.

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

## License

The project's original code and documentation are released under the MIT License. Third-party datasets, libraries, and model weights have their own terms. See [LICENSE](LICENSE).
