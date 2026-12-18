# Local inspection API

From the repository root, install the pinned requirements and run `python -m scripts.inspection_api`. The server listens on `http://127.0.0.1:8765` and creates `outputs/inspection.sqlite`. Use `--database` to open an existing replay database. Saved evidence works offline. Fresh operating-state predictions use the official [sensor-v1.0.0 checkpoint](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/releases/tag/sensor-v1.0.0) in `checkpoints/sensor-v1.joblib` (or `--model`). The API verifies its release SHA-256 before loading it.

## Operator dashboard demo

Use the [clean-checkout checklist and test log](dashboard_recovery.md) for
the offline recovery exercise, including the automated restart test.

From the repository root, use the project Python environment and start the server with a separate demo database.

~~~sh
python -m scripts.inspection_api --database outputs/dashboard-demo.sqlite
~~~

1. Open [the local dashboard](http://127.0.0.1:8765/) and click **Replay synthetic demo**. It submits the bundled saved observations through `/api/samples`. Running it again reuses the same saved passes. The demo needs no model checkpoint.
2. Select `dashboard-demo` and `joint-07`. The latest pass, `pass-003`, shows **Unavailable data** and the invalid-input reasons. Choose `pass-001` for **Complete data**, the normal sensor reading, and the saved belt illustration.
3. Open **Inspect · pass-002** from Recent alerts. It selects the exact saved pass and shows **Degraded data**, the vibration warning, the sensor capture time and quality, and the missing camera. The sensor history still includes all three passes for the current joint.
4. Leave the tab open and stop the server with Ctrl+C. Click **Refresh** and confirm the API-unavailable message appears. Restart with the same database path and click **Retry API connection**. The saved run and its alerts are readable again.

## Submit and read the dashboard fixture

Run this PowerShell example in a second terminal.

~~~powershell
$api = 'http://127.0.0.1:8765/api'
$records = Get-Content tests/fixtures/replay_sync/dashboard_demo.json -Raw
$result = Invoke-RestMethod "$api/samples" -Method Post -ContentType application/json -Body $records
$result.storage
$runs = (Invoke-RestMethod "$api/runs").runs
$key = ($runs | Where-Object run_id -eq 'dashboard-demo').run_key
(Invoke-RestMethod "$api/runs/$key/events").events | Select-Object pass_id,status,data_status
~~~

A fresh database returns HTTP 201 with `"storage":{"inserted":3,"unchanged":0}`. The response also contains the full replay `events`, `summary` and `rejected`. The ordered events are `pass-001/no_alert/complete`, `pass-002/inspect/degraded` and `pass-003/insufficient_data/unavailable`. Retrying returns HTTP 200 with three unchanged rows. A changed payload under an existing event identity returns HTTP 409 and rolls back the batch.

## Predict from a sensor sample

POST a nonempty JSON array in the [replay input format](replay_sync_contract.md). To run the sensor model, replace a valid sensor record's `evidence` with `readings` and set its model version to `sensor-v1.0.0`. Include saved vision evidence for the same pass if available. Send all passes that should share fusion history together in capture order or as an unordered batch. A separate submission starts a new replay history. Use a new run ID for a different experiment.

~~~powershell
$pair = @(($records | ConvertFrom-Json)[0,1])
$pair | ForEach-Object { $_.run_id = 'raw-sensor-demo' }
$pair[0].PSObject.Properties.Remove('evidence')
$pair[0] | Add-Member -NotePropertyName readings -NotePropertyValue @{belt_speed_mps=3.72; motor_temp_c=57.4; motor_current_a=248.6}
$prediction = Invoke-RestMethod "$api/samples" -Method Post -ContentType application/json -Body (ConvertTo-Json -InputObject $pair -Depth 12)
$prediction.events[0].sensor.reading.evidence.state
~~~

Expected operating-state label for these values is `belt_break`. Each branch includes its availability and saved reading. Omit an absent modality to get `availability: missing`. Invalid replay records return HTTP 422 with rejection details and no writes. For example, submitting `[]` returns `{"error":"Send a nonempty JSON array of replay records.","details":null}`. Missing or incorrect sensor weights return HTTP 503 for fresh predictions.

## Saved-run calls

| GET path under `/api` | Response |
| --- | --- |
| `/runs` | `runs[]` with opaque run key, origin, dataset, run ID, pass count, latest event ID and time. |
| `/runs/{run_key}/joints` | `joints[]` with joint ID (possibly null), count and latest event. |
| `/runs/{run_key}/events` | `events[]` in SQLite order by evaluation time then event ID. Filters include `joint`, `unknown_joint=true`, and `status`. Page with `limit` (1–500, default 100) and `after` set to the preceding response's `next_cursor`. |
| `/events/{event_id}` | Full event with reasons, sync metadata and branch availability. |
| `/events/{event_id}/evidence/vision` | Saved PNG or JPEG bytes, or HTTP 404. References start with the configured evidence directory's name, such as `samples/belt_sample_1.png`. Use `--evidence-root` to select another image directory. |
