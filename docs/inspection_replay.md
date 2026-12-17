# Offline inspection replay and storage

## Save a synchronized capture

From the repository root, build and save a synthetic inspection in one command.

~~~powershell
python -m scripts.capture_replay tests/fixtures/bench_sensor_log.json tests/fixtures/capture_predictions.json --database outputs/capture-demo.sqlite
~~~

Start `python -m scripts.inspection_api --database outputs/capture-demo.sqlite --evidence-root samples`
and open [the dashboard](http://127.0.0.1:8765/). Select synthetic run
`run-01`, `joint-07`, `pass-1`. The logger's sequence 11 has a +20 ms correction,
leaving 4 ms to the photo. The fixture sensor score of 0.91 triggers inspection.
The saved photo detections come from `export_photo_replay_record` using
`tests/fixtures/photo_fixture.json` and confidence 0.05. The original
`samples/belt_sample_1.png` is shown with the saved boxes. Check the branch reasons,
source IDs, model versions, evidence references and original timestamps in pass details.
Pass 3 has invalid sensor data and no camera. Pass 4 has only the camera.
Repeating the command reports four unchanged events. Changed payloads under an
existing event ID are refused. Use a fresh database for a different experiment.

Supply a sensor log with one reference frame per pass. A complete
`bench_camera_capture.build_capture_record` can replace the short frame entry.
When using a crop, give the camera record and photo export the same portable
crop reference under the configured evidence root. The second file is an array
of saved sensor and photo replay records. The time of the selected sensor
sample (nearest after correction) must match its prediction. No predictions
are inferred from raw values. A missing prediction leaves the observed input
unknown or invalid. An absent modality stays missing. Conflicting identity,
clock or image metadata and out-of-tolerance pairs are rejected before fusion.
Use `--tolerance-ms` to change the default 250 ms. Duplicate predictions are
ambiguous and stop the import.

The JSON output includes `timing` (sample sequence, gaps, offsets and residuals),
`records` (replay inputs), `rejected` (including orphan predictions), events
and storage counts. Keep that report with the input log for audits. SQLite
stores the accepted events and their branch readings. This example supplies
no physical synchronization measurements.

## Replay existing records

Use the synchronized replay record JSON array described in [the input contract](replay_sync_contract.md). Each record carries a saved model result, its source and model version, and the capture clock details. An optional evidence_ref string points to the source image, recording, or artifact. Replay passes the reference through as text.

Run the bundled synthetic example from the repository root.

~~~powershell
python -m scripts.inspection_replay run tests/fixtures/replay_sync/replay_cases.json --database outputs/inspection.sqlite
python -m scripts.inspection_replay read outputs/inspection.sqlite
~~~

Omit the database argument to replay in memory. Output includes per-pass reasons, branch availability and evidence, synchronization status, and rejected records or matches. Replay orders results by the latest aligned capture time for each pass and uses that same time to evaluate freshness. An earlier observation can contribute to persistence only within the same dataset, run, clock domain, and joint. Original capture timestamps and clock provenance remain in the evidence.

SQLite writes each replay in one transaction. Event IDs are stable for each schema version, inspection policy version, origin, dataset, run and pass. An identical retry reuses the saved events. A conflicting retry fails and rolls back the batch. Use a separate database for experiments that change a replay's input records or time settings under the same IDs.

The smoke run uses synthetic evidence. Recorded-data runs can use the same command after the sensor and camera have exported their results in the replay contract. Camera inference and paired bench validation are tracked separately.
