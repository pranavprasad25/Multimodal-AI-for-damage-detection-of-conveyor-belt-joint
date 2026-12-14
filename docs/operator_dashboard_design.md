# Operator dashboard design (T29)

The saved-run view answers which joint needs inspection, why the rule fired, and which readings were available at that pass. Show the source of the run and the selected pass time in every detail view. This design uses the [offline replay and SQLite contracts](inspection_replay.md) from #92 and #95 and defines the local API handoff for T31 (#103).

## Saved synthetic run

From the repository root, use a fresh SQLite path for the [dashboard fixture](../tests/fixtures/replay_sync/dashboard_demo.json).

~~~sh
python -m scripts.inspection_replay run tests/fixtures/replay_sync/dashboard_demo.json --database outputs/dashboard-demo.sqlite
python -m scripts.inspection_replay read outputs/dashboard-demo.sqlite
~~~

Select synthetic dataset `dashboard-synthetic-v1`, run `dashboard-demo`, and joint `joint-07`. The same joint has three ordered passes. The photo reference points to a bundled belt illustration. All readings, decisions, and timestamps in the example are synthetic.

## Wireframes

### Run overview and selected pass

~~~text
Operator dashboard                                     Saved replay · Synthetic
Run [dashboard-demo ▾]   Joint [joint-07 ▾]   Pass [pass-001 · 12:00:04 UTC ▾]

No alert                                                Complete data
Sensor normal · No crack above review threshold         Sensor ✓   Camera ✓

Recent alerts for this joint             Sensor history                 Photo evidence
12:00:10  Inspect · pass-002  [Open]     Score 0–1                      [Belt illustration]
          High vibration anomaly        12:00:04  Normal · 92%          Captured 12:00:04 UTC
                                         12:00:10  Anomaly · 0.91       No crack detected
                                         12:00:16  Invalid · gap        [Open image]
~~~

Default to the latest saved pass for the selected joint. Selecting an alert opens its exact `event_id` and updates condition, reasons, and photo together. History stays in run order and marks the selected pass. Label the alert list and history as saved-run views so later passes remain recognizable when inspecting an older event. On narrow screens, stack condition and reasons, alerts, sensor history, and photo in that order. Use status text and icons together, with keyboard access to all selectors and alert rows.

### Degraded and unavailable detail

~~~text
pass-002 · 12:00:10 UTC                  pass-003 · 12:00:16 UTC
Inspect · Degraded data                   Insufficient data · Unavailable
High vibration anomaly                    Sensor reading invalid
Sensor available  |  Camera missing      Camera reading invalid

Anomaly score 0.91                        Sensor history shows a gap
Photo unavailable for this pass           Photo unavailable for this pass
~~~

| Saved pass | Inspection and data badges | Evidence behavior |
| --- | --- | --- |
| `pass-001` | No alert · Complete | Show the saved illustration and an empty detection result. Show normal operating state and its probability. |
| `pass-002` | Inspect · Degraded | Keep the inspection decision, reason, and anomaly score visible. Show a missing camera message in the photo panel. |
| `pass-003` | Insufficient data · Unavailable | Show both invalid-input reasons and a gap in history. Keep the earlier inspection in Recent alerts. |

A failed photo lookup gets a panel-level “Saved photo unavailable” message. Valid saved detections and the inspection status remain visible. An empty detection array means no crack detection for an evaluated frame. Missing, stale, invalid, or unknown-quality evidence gets its recorded availability label. Show “No saved passes” for an empty selection and “Could not load saved replay” with Retry for storage or network errors. A missing model or checkpoint during a fresh inference request belongs in that request's error state. Saved runs open without loading model weights.

## Field map

| View | Saved payload fields and display |
| --- | --- |
| Run and joint selection | Use `origin`, `sync.dataset_id`, and `run_id` together as the run key. Group by `joint_id`, with an Unknown joint option for null. Identify pass rows by `event_id` and display `pass_id` plus `evaluated_at`. Preserve SQLite order `(evaluated_at, event_id)`. Label `origin: synthetic` as Synthetic everywhere. |
| Condition and data badges | Map `status` to No alert, Review, Inspect, Priority inspection, or Insufficient data. Map `data_status` to Complete, Degraded, or Unavailable independently. Use `sensor.availability` and `vision.availability` for branch labels. Show replay evaluation time explicitly. |
| Recent alerts and reasons | List saved passes with `status` of `review`, `inspect`, or `priority_inspection`, newest first. Each row shows `evaluated_at`, joint/pass, status, and the translated `reasons[]`. Keep original reason codes and branch `reason` fields in details. Surface `previous_sensor` when a prior reading contributes. Rows represent qualifying passes. |
| Sensor history | Use `sensor.reading.aligned_at` as the sample time and expose `captured_at`, `source_id`, `model_version`, and `quality` in details. Plot anomaly `evidence.score` on a 0–1 scale. Show operating `evidence.state` categorically and `probabilities[state]` when present. Use separate tracks and gaps for unavailable evidence. Numeric raw readings such as temperature require a separate documented time series. |
| Photo evidence | Resolve `vision.reading.evidence_ref` through the local API. Use `vision.reading.evidence.detections[]` for `label`, `confidence`, and normalized `box` coordinates. Draw boxes over the matching image at its rendered bounds. Show capture time, source, model version, and quality. A null reference leaves the metadata and detections available in text when present. |

## Local API handoff (T31)

These are proposed read calls for the saved-run view. The backend can derive the selections from SQLite event payloads, using the stored time and event ID as the ordering keys. The dashboard opens evidence through an event-scoped request so the server can resolve an allowed local reference.

| Call | Response and use |
| --- | --- |
| `GET /api/runs` | Run keys (`origin`, `dataset_id`, `run_id`), pass counts, and latest evaluation times. Populate the selector and its replay provenance label. |
| `GET /api/runs/{runKey}/joints` | Joint IDs including a null group, pass counts, and latest event IDs. `runKey` encodes the composite identity. |
| `GET /api/runs/{runKey}/events` | Ordered saved payloads. Support joint filtering (all, exact joint, or unknown), cursor pagination using `(evaluated_at, event_id)`, and a status filter for recent alerts. The same payloads supply history and input availability. |
| `GET /api/events/{eventId}` | One saved payload with decisions, reasons, evidence, versions, and branch availability. Use for an alert opened from any page of the run. |
| `GET /api/events/{eventId}/evidence/vision` | Image bytes and content type for a resolvable reference. Return an explicit missing-image response when the reference or file is absent. Resolve references within configured evidence roots. |

Use empty arrays for valid collections with no entries, a consistent error body for missing IDs or evidence, and a separately identifiable storage failure. Clear prior run detail when selection changes and ignore stale responses. Replay rejections are emitted by the run command and currently are not stored in SQLite. Showing that diagnostic history would require persisting it alongside the run.
