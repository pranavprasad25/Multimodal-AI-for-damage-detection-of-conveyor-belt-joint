# Sensor v1 frozen-holdout evaluation

The released Random Forest correctly classified 29 of 30 held-out conveyor operating states. The single missed fault was source row ID 32 (zero-based, excluding the CSV header). Its recorded label was 跑偏 (`misalignment`), and the model predicted 正常 (`normal`). All six recorded normal rows were classified correctly.

| Model | Correct | Accuracy | Macro F1 | False alarms on normal rows |
| --- | ---: | ---: | ---: | ---: |
| Released Random Forest | 29/30 | 96.7% | 0.9664 | 0/6 (0%) |
| Majority-class baseline | 6/30 | 20.0% | 0.0667 | 6/6 (100%) |

The baseline used only training labels. All five classes tied at 24 training rows each, and scikit-learn's most-frequent classifier selected `belt_break` for every row. A false alarm here means that a recorded normal row received any fault label.

## Results by recorded class

| Source label | Model class | Test rows | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| 断带 | belt_break | 6 | 1.000 | 1.000 | 1.000 |
| 高温 | high_temperature | 6 | 1.000 | 1.000 | 1.000 |
| 跑偏 | misalignment | 6 | 1.000 | 0.833 | 0.909 |
| 正常 | normal | 6 | 0.857 | 1.000 | 0.923 |
| 打滑 | slip | 6 | 1.000 | 1.000 | 1.000 |

The confusion matrix shows counts. Rows are actual operating states and columns are predictions.

| Actual / predicted | belt_break | high_temperature | misalignment | normal | slip |
| --- | ---: | ---: | ---: | ---: | ---: |
| belt_break | 6 | 0 | 0 | 0 | 0 |
| high_temperature | 0 | 6 | 0 | 0 | 0 |
| misalignment | 0 | 0 | 5 | 1 | 0 |
| normal | 0 | 0 | 0 | 6 | 0 |
| slip | 0 | 0 | 0 | 0 | 6 |

With six examples per class, one missed example changes that class's recall by 16.7 percentage points. The equal class counts describe this dataset. A working conveyor can have a different mix of conditions, so precision and alarm frequency can change. The CSV has no timestamps, run IDs, machine IDs, or splice-specific outcomes. Independence across runs, field false alarms per hour, and rupture warning time remain unmeasured. Keep this split frozen and use separate data for future model selection.

## Reproduce the result

Use the project's Python 3.11 environment. Place the original CSV under the documented data root and download the released `sensor-v1.joblib` into `checkpoints/`. The source is Kejun Shen's Figshare v1 CSV (MD5 `73e76d398eed7383bc34a7ca2f32b17b`). The checkpoint SHA-256 is `09bcda75599b6d38a57159009b57123f3fc81fb45aad69583c56f79129564f3d`. [Dataset setup](../README.md#dataset-setup) · [Source CSV](https://doi.org/10.6084/m9.figshare.19804159.v1) · [Model release](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/releases/tag/sensor-v1.0.0)

```bash
python scripts/prepare_sensor_data.py --verify-checksum --seed 42 --test-size 0.2
python -m scripts.evaluate_sensor
```

The first command reproduces the original stratified split of 120 training and 30 test rows. If those files already exist, run just the second command. The evaluator verifies the release and its split hashes, accepts Windows or Unix CSV line endings, and uses the saved pipeline for inference. Its JSON output includes both models' per-class metrics, confusion matrices, input hashes and misclassified forest row IDs. Use `--model PATH` and `--data-dir DIRECTORY` for other local locations.
