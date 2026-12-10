# Evidence contract and inspection rules

The version 1 contract accepts one observation with optional sensor and camera results. Replay is responsible for matching records to a run and pass before sending them to the inspection rules.

## Event fields

| Field | Meaning |
| --- | --- |
| schema_version | Integer 1. |
| origin | Use recorded for real inputs and synthetic for fixtures. Use synthetic when any evidence in the event is simulated. |
| run_id, joint_id, pass_id | Optional nonempty identifiers. Use null or omit an identifier when it is unknown. |
| sensor, vision | Omit the branch or use null when there is no result. A supplied branch carries source_id, model_version, captured_at, quality, and evidence. |

Use timestamps with an explicit UTC offset. A source ID identifies the device or input stream. A model version identifies the checkpoint that produced the evidence. Use quality valid, unknown, or invalid. Evidence is required for valid results. A result with unknown or invalid quality can carry evidence for investigation, and the rules exclude it from the decision.

- **Sensor operating state.** The sensor evidence uses kind operating_state and the state returned by the released sensor model. The optional probabilities map holds all five documented class probabilities and sums to 1. The Python function predict_evidence in scripts/sensor_model.py returns this evidence using the checkpoint and the same input validation as the manual CLI. The caller supplies the capture time, provenance, and quality.
- **Vibration anomaly.** Use kind vibration_anomaly and a score in [0, 1], where higher means more anomalous. A future adapter must define how its benchmark scores are converted to this scale before emitting real evidence.
- **Vision.** Supply a detections array, empty when an evaluated image has no crack detections. Each detection has label crack, confidence in [0, 1], and a box given as four normalized coordinates in left, top, right, bottom order. The live camera adapter depends on the trained vision model.

## Exercise the rules

Save the following synthetic event as event.json.

~~~json
{
  "schema_version": 1,
  "origin": "synthetic",
  "run_id": "fixture-run",
  "joint_id": "fixture-joint",
  "pass_id": "fixture-pass",
  "sensor": null,
  "vision": {
    "source_id": "fixture-camera",
    "model_version": "fixture-vision-v1",
    "captured_at": "2026-01-01T12:00:04Z",
    "quality": "valid",
    "evidence": {
      "detections": [
        {"label": "crack", "confidence": 0.91, "box": [0.2, 0.3, 0.4, 0.5]}
      ]
    }
  }
}
~~~

~~~powershell
python -m scripts.fuse_inspection event.json --at 2026-01-01T12:00:05Z
~~~

The example returns priority_inspection with degraded data, explains that the sensor is missing, and retains the detection. The output includes rule and schema versions, evaluation time, branch evidence, and reason codes. Output is deterministic at the given evaluation time.

## Version 1 policy

| Input | Decision |
| --- | --- |
| Crack confidence at least 0.80 or belt_break probability at least 0.80 | Priority inspection |
| Other abnormal operating state with probability at least 0.80, or vibration anomaly score at least 0.80 | Inspect |
| Crack confidence from 0.50 up to 0.80, an abnormal state with unknown or lower confidence, or a normal prediction with probability below 0.50 | Review |
| Inspect-level sensor evidence and a review-level crack in an event with a known run and pass | Priority inspection |
| Same inspect-level sensor warning in the immediately preceding fresh observation for the same run, joint, origin, source and model | Priority inspection |

Provide the preceding observation with --previous for the persistence rule. Its capture time must be earlier than the current sensor capture time. The result carries the prior sensor evidence when it contributes to escalation.

The rules retain the strongest available decision. Evidence is available when valid and captured between the evaluation time minus --max-age-seconds (default 5) and the evaluation time, inclusive. Missing, future, stale, unknown-quality, and invalid-quality inputs have distinct reasons. Both available branches yield complete data, one yields degraded data, and zero yield unavailable data with insufficient_data. A no_alert result means the available inputs triggered no rule.

The thresholds and age limit are provisional settings for exercising the inspection logic. The sensor operating-state classifier describes the present readings. Calibrated thresholds, a live vision adapter, record matching, and performance on synchronized recordings depend on the remaining project tasks.
