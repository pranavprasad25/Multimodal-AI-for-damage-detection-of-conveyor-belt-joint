# Offline inspection replay and storage

Use the synchronized replay record JSON array described in [the input contract](replay_sync_contract.md). Each record carries a saved model result, its source and model version, and the capture clock details. An optional evidence_ref string points to the source image, recording, or artifact. Replay passes the reference through as text.

Run the bundled synthetic example from the repository root.

~~~powershell
python -m scripts.inspection_replay run tests/fixtures/replay_sync/replay_cases.json --database outputs/inspection.sqlite
python -m scripts.inspection_replay read outputs/inspection.sqlite
~~~

Omit the database argument to replay in memory. Output includes per-pass reasons, branch availability and evidence, synchronization status, and rejected records or matches. Replay orders results by the latest aligned capture time for each pass and uses that same time to evaluate freshness. An earlier observation can contribute to persistence only within the same dataset, run, clock domain, and joint. Original capture timestamps and clock provenance remain in the evidence.

SQLite writes each replay in one transaction. Event IDs are stable for each schema version, inspection policy version, origin, dataset, run and pass. An identical retry reuses the saved events. A conflicting retry fails and rolls back the batch. Use a separate database for experiments that change a replay's input records or time settings under the same IDs.

The smoke run uses synthetic evidence. Recorded-data runs can use the same command after the sensor and camera have exported their results in the replay contract. Camera inference and paired bench validation are tracked separately.
