# Figshare v1 sensor CSV audit

The original file contains **150 rows, five numeric measurements and one operating-state label**. All 750 measurement cells are finite numbers. Each column has zero blanks, nonnumeric entries and non-finite values. All 150 labels are present and recognized.

The authors describe these as historical coal-mine conveyor monitoring records selected to represent five operating states. The audited file is Kejun Shen's `dataset.csv`, Figshare version 1, file ID `35203396`, 4,848 bytes. Its MD5 matches the publisher's `73e76d398eed7383bc34a7ca2f32b17b`. [Versioned dataset](https://doi.org/10.6084/m9.figshare.19804159.v1) · [Publisher file metadata](https://api.figshare.com/v2/articles/19804159/versions/1) · [Study, section 2.3 and Table 1](https://doi.org/10.1371/journal.pone.0277352)

| Original header, in file order | Meaning | Unit | Observed min | Observed max | Use in v1 |
| --- | --- | --- | ---: | ---: | --- |
| `皮带速度m/s` | Belt speed | m/s | 1.86 | 4.32 | Input |
| `电机温度℃` | Motor temperature | °C | 51.4 | 93.4 | Input |
| `电机电流A` | Motor current | A | 208.3 | 321.3 | Input |
| `滚筒温度℃` | Drum temperature | °C | 56.3 | 61.4 | Excluded |
| `皮带张力MP` | Belt tension | MPa, per Table 1 | 8 | 28 | Excluded |
| `皮带运行状态` | Recorded operating state | Categorical | — | — | Target |

The tension header ends in `MP`. Table 1 explicitly gives MPa and places tension before drum temperature. The CSV reverses those two columns. The audit reads the CSV headers and preserves its order. These extrema describe all 150 source rows. The released CLI uses training-only ranges for its warnings. [Table 1](https://doi.org/10.1371/journal.pone.0277352.t001)

| Original value | Project label | Rows |
| --- | --- | ---: |
| 正常 | `normal` | 30 |
| 打滑 | `slip` | 30 |
| 跑偏 | `misalignment` | 30 |
| 高温 | `high_temperature` | 30 |
| 断带 | `belt_break` | 30 |

There are **zero duplicate rows** under each of three checks: all six original text fields, all five numeric measurements together, and the three numeric v1 inputs together. Counts exclude the first occurrence of each combination. Unique readings cannot establish independence across operating runs.

The CSV has no vibration measurements, timestamps, machine or run IDs, joint identifiers, or time-linked splice failure outcomes. It supports classification of a recorded operating state from simultaneous columns. Estimating advance warning, locating a failed joint, or validating transfer to another conveyor requires additional data. The balanced label counts describe this selected sample; mine operating prevalence is unknown.

## Reproduce

From the repository root, activate the project environment, configure the local original CSV as described in [dataset setup](../README.md#dataset-setup), then run:

```bash
python -m scripts.audit_sensor_source
```

Alternatively pass `--input PATH`. The command opens the file read-only, verifies the published checksum, and prints aggregate JSON to the terminal. It exits with an error on different source bytes. The raw CSV and generated tables stay outside Git history.
