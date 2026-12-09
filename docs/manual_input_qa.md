# Manual sensor input checks

The [sensor-v1.0.0 contract](contracts/sensor-v1.0.0.json) records the interface used by this suite. Its contract test compares the ordered inputs, units, original labels, and target with preprocessing constants, checkpoint metadata, and fitted pipeline names and classes. Running the suite against the published asset also checks the recorded training ranges and source checksum. The [source audit in PR #68](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/pull/68) gives the full-dataset ranges and unit evidence.

The QA suite compares the prediction printed by both CLI modes with a direct call to the saved pipeline. Named flags are passed in a different order from the pipeline columns. The interactive test checks the sequence and units of all three prompts.

## Release results

These two fresh readings were absent from the 150-row source table. Both CLI modes and the direct pipeline returned the following labels using [sensor-v1.0.0](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/releases/tag/sensor-v1.0.0). They are test inputs with unknown actual operating states.

| Belt speed (m/s) | Motor temperature (°C) | Motor current (A) | Prediction from all three paths |
| ---: | ---: | ---: | --- |
| 3.87 | 53.21 | 241.34 | `belt_break` |
| 3.12 | 87.63 | 265.47 | `slip` |

| Input case | Observed CLI behavior |
| --- | --- |
| Incomplete flags, empty prompted speed, input ends before current | Exits with an error before producing a prediction. |
| Nonnumeric reading, NaN, positive or negative infinity | Identifies the affected field and rejects the input. |
| Negative belt speed or motor current | Rejects the negative reading. |
| Speed of 0.41 m/s with 53.21 °C and 241.34 A | Warns that speed is outside the training range and still returns a model prediction. |
| Speed and temperature values exchanged (53.21 m/s and 3.87 °C) | Warns on both fields and returns a prediction. The warning cannot identify which value the operator intended. |
| Saved metadata column order disagrees with the fitted pipeline | Rejects the altered checkpoint before inference. |

A plausible but mistaken reading within a field's training range passes validation. For example, an operator can enter 3.88 m/s when the instrument shows 3.87 m/s. The CLI has no independent measurement to check that entry. Predictions from out-of-range inputs have unverified accuracy.

## Reproduce

Run from the repository root with the Python 3.11 environment and pytest installed. The default test uses a temporary model trained on a small labeled synthetic fixture for offline CI.

```bash
python -m pytest tests/test_manual_sensor_input.py -q
```

To repeat the same checks with the team's downloaded checkpoint in PowerShell, set the path for this run. The test verifies the release SHA-256 before loading it.

```powershell
$env:CONVEYOR_QA_CHECKPOINT = (Resolve-Path .\checkpoints\sensor-v1.joblib).Path
.\.venv\Scripts\python.exe -m pytest tests/test_manual_sensor_input.py -q
Remove-Item Env:CONVEYOR_QA_CHECKPOINT
```

To try the first case by hand, run `python -m scripts.sensor_model predict` and enter the table values in prompt order. For named flags, run `python -m scripts.sensor_model predict --motor-current-a 241.34 --belt-speed-mps 3.87 --motor-temp-c 53.21`.
