# Sensor log and camera-pass synchronization

Ingest one recording session with one sensor stream and one camera reference clock. Run the fixture from the repository root.

~~~sh
python -m scripts.bench_sensor_log tests/fixtures/bench_sensor_log.json --tolerance-ms 250
~~~

The JSON report retains the complete input under `capture`, including the original device timestamps, channel values, units and reference observations. Redirect stdout to a file to save the report. Supply a separate capture file for each run or device clock reset.

## Capture fields

| Field | Input |
| --- | --- |
| Run identity | `origin` (`synthetic` or `recorded`), `dataset_id`, `run_id`, `sensor_source_id`, `camera_source_id`. |
| Channel units | `units` maps each channel name to its unit. Each sample supplies those channels in `values`. |
| Sensor samples | In acquisition order, record device `sequence`, timezone-aware `captured_at`, independent trigger `pass_id`, optional `joint_id`, `quality` (valid or invalid), and `values`. Multiple samples can belong to one pass window. |
| Camera frames | Select one reference frame per pass. Supply the camera's original `captured_at`, the same trigger's `pass_id`, optional `joint_id` and `frame_ref`. An unreadable joint marker can use a null joint ID if the trigger identifies the pass. |
| Clock reference | Name the camera time base in `clock.clock_domain`. Record `reference_id`, `sensor_at` and `camera_at` for each common pulse in `clock.references`. The first pulse sets the offset. Alternatively supply `clock.offset_ms` and `clock.offset_source` (including zero for a shared clock). |

Aligned sensor time equals original sensor time plus the signed offset. Each reference residual is the observed camera-minus-sensor time minus that offset. Use later independent pulses to check for changing offset during a run. A single calibration pulse provides no independent drift measurement.

For each trigger pass, choose the observed sensor sample nearest the frame time after alignment. The [T24 matcher](replay_sync_contract.md) checks run, pass, joint, clock domain and tolerance. The report gives the selected sequence, all sequences in that window, absolute alignment delta, missing modalities and rejection reasons. Each pass includes T24 capture-only records carrying source and clock provenance. Model evidence can be added after inference. Sequence gaps count drops between observed samples. Drops before the first or after the last sample require independent stream counters. Invalid readings are reported by sequence and remain in the log.

## Fixture result

| Pass | Sensor sequences | Result |
| --- | --- | --- |
| pass-1 | 10, 11 | Paired to sequence 11, residual distance 4 ms. |
| pass-2 | 13 | Paired to sequence 13, residual distance 12 ms. |
| pass-3 | 14 | Sensor only. Sequence 14 is flagged invalid. |
| pass-4 | — | Camera only. |

The synthetic clock offset is +20 ms. The second reference pulse has a +2 ms residual. One sample (sequence 12) was dropped. The image references point to bundled illustrations. Physical timing validation remains open in [#142](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/142) pending the approved T34 setup and [T35 camera/reference arrangement](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/139). For the bench report, archive the original capture, identify the shared trigger and report independent reference residuals, pass deltas and sequence gaps with the rig's operating conditions.
