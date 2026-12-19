# Bench inventory and capture sheet

**Status on 18 December 2026 · Draft for lab review. No approval or physical
recordings are on file.** Use this sheet to record the lab's decisions.
It does not authorize operation. Keep the original signed procedure and raw
data in the team's approved storage outside the repository.

## Rig inventory review · 19 December 2026 · draft-1

The repository has no dated physical inventory or signed procedure for the actual rig. The following entries are unknown until the lab and workflow owners confirm them. Use **Unavailable** only when the lab confirms an item is absent. **Unknown** means it has yet to be verified.

| Area | Actual rig status | Review owner |
| --- | --- | --- |
| Rig identity, equipment revision, guards, access limits and permitted mounts | Unknown | Pramit with the lab |
| Camera mount, field of view, frame size and rate, exposure, gain, lighting, crop and marker | Unknown | Mithun (T35) |
| Logger and sensor mounts, available channels, axes, ranges, units and acquisition rates | Unknown | Pranav (T36) and Rohit (T37) |
| Shared trigger, clock domain, timestamp units, alignment tolerance and drift | Unknown | Pranav with Mithun |
| Safe operating envelope, stop criteria, healthy repeats, comparison cases and storage destination | Unknown | Lab approver with Pramit |

The [offline run register](bench_run_register.json) contains zero approved runs. After written lab confirmation, record the dated equipment revision and a permitted approval reference. Add one entry per acquisition with a unique `run_id`, setting/case reference, operator, equipment revision, approved storage destination, and relative `run.json` reference. Check uniqueness across the dataset before handing the same ID to the camera and logger owners. Keep full approval evidence and restricted paths in approved team storage.

The supported cases today are offline synthetic camera, logger and healthy-calibration checks. Physical healthy or comparison runs require the named lab approver, procedure revision, approval timestamp, permitted settings, stop criteria and approved repeat counts. T35–T37 owner review and real recording checks are pending. The [T33 recovery walkthrough](dashboard_recovery.md) has an automated check and a prior rehearsal. The [independent walkthrough and handover](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/136) still await teammate confirmation. Any lab-approved handover should be linked here once available.

## Approval record

Pramit coordinates the lab review. Replace each unknown with a verified
entry and a reference to the approved procedure. Preserve previous revisions.

| Field | Verified value |
| --- | --- |
| Lab, rig ID, belt type, joint types, specimen IDs | Unknown |
| Procedure ID, revision, approval evidence path | Unknown |
| Lab approver, date and timezone, authorized operator | Unknown |
| Permitted speeds, loads, duration and repeat count for each setting | Unknown |
| Allowed healthy and comparison cases, specimen inspection or proxy | Unknown |
| Lab stop criteria, stop authority and restart authorization | Unknown |
| Allowed mounts, guards, access limits and equipment checks | Unknown |
| Approved storage, access owner and retention period | Unknown |

Record only lab-approved cases. If approval, operating limits or stop
criteria are absent, defer capture. Use the [offline demo](dashboard_recovery.md)
for rehearsal. No fixture setting is a recommended speed, load or limit.

## Instrument inventory

| Owner and signal | Required entry from the lab | Current evidence |
| --- | --- | --- |
| Rohit · acceleration | Sensor and logger IDs, mounting point, axes, range, channel order, units, sampling Hz, calibration date | Unknown. The example uses m/s². |
| Pranav · speed, position, temperature and current | Available channels and device IDs, units, sampling Hz, timebase and known missing signals | Unknown. The operating-state model expects m/s, °C and A. |
| Mithun · camera | ID, approved mount, field of view, dimensions, FPS, exposure, gain, lighting, crop, marker region and encoder fallback | Unknown. The [saved-frame example](bench_camera_capture.md) uses 640 × 360. |
| Pranav · common timing | Trigger type and source, pulse identifiers, clock domain, logger and camera time units, tolerance and drift limits | Unknown. The [logger fixture](bench_sensor_log.md) uses two reference pulses. |
| Pramit · reference labels | Observer, evidence source, label version, pass identification, conditions, exclusions and predefined endpoint if any | Unknown. Record the label independently of model output. |

## Allocation before recording

1. Record the approved setting table below. The initial experimental design
   requests two approved speeds at one fixed load. If the lab allows fewer,
   document the limitation. Do not extrapolate beyond measured settings.
2. Reserve distinct healthy acquisitions per setting for fit, threshold
   tuning and unseen evaluation. Record the agreed repeat counts. Keep
   specimen and session groups together when allocating the T38 holdout.
   No calibration or development sample can also be paired holdout data.
3. Assign run IDs before review, for example `<rig>-<session>-<setting>-<take>`.
   All devices use the same ID. Use `pass-001`, `pass-002` and so on from the
   shared trigger. Preserve each device's original timestamp, including its
   timezone. An unknown joint remains null even if its pass is known.
4. Record a reference pulse for offset and a distinct check pulse for
   residual error. Keep gaps, dropped samples and rejected pairs. A missing
   sensor or camera by itself does not remove a labeled reference pass.
5. Log the actual condition and independent evidence for every comparison.
   Distinguish a proxy from a physical defect. Mark downtime and unknown
   ground truth as excluded intervals. If an endpoint or verified clock
   mapping is unavailable, leave lead time unavailable.

| Setting ID | Approved RPM and load | Healthy fit / tune / holdout repeats | Approved comparisons and repeats | Run IDs and procedure reference |
| --- | --- | --- | --- | --- |
| A (proposed) | Unknown | Unknown / unknown / unknown | Unknown | Unassigned |
| B (proposed) | Unknown | Unknown / unknown / unknown | Unknown | Unassigned |

## Copy this record for each acquisition

Use the [JSON recording sheet](bench_run_template.json) for the handoff.
Null entries are unverified. Keep one copy per run under
`<approved-root>/<dataset_id>/<run_id>/`. Store the full T38 manifest at
the dataset root and record references relative to that root.

The [synthetic handoff test](../tests/test_bench_run_handoff.py) projects a single draft run from the JSON sheet into the T35 camera command, T36 capture log and T37 calibration manifest. Run `python -m pytest -q tests/test_bench_run_handoff.py` to check that the camera and logger retain the shared run and pass identity and that calibration accepts the synthetic run. Each workflow consumes its own input format.

| Evidence | Relative location | Verification |
| --- | --- | --- |
| Rig, approvals and run metadata | `<run_id>/run.json` | Match the approved setting and current procedure revision. |
| Raw measurements, frames and labels | `<run_id>/sensor.csv`, `<run_id>/video.mp4`, `<run_id>/labels.json` | Record SHA-256 hashes and preserve originals. Use actual extensions. |
| Timing and camera records | `<run_id>/capture.json`, `<run_id>/frames/` | Check both pulse IDs, per-pass deltas, unusable frames, marker identity and offsets. |
| Predictions and replay | `<run_id>/predictions.json`, `<run_id>/replay.json` | Retain model IDs, hashes, evidence references, reasons and rejections. |
| Split and evaluation | `manifest.json`, `frozen.json`, `holdout.json`, `comparison.json` | Verify the full split before scoring. Record run-level results and denominators. |

## Offline checks and remaining measurements

The following checks used **synthetic fixtures** on 18 December. These
observations cannot establish camera reliability, timing error or false
alert rates on a real rig.

| Check | Observed in the fixture | Needed from the rig |
| --- | --- | --- |
| [Camera](bench_camera_capture.md) | The sample marker was unreadable. Matching encoder pulse 1 supported the operator joint. Blur score 29.98. | Retain readable and missed examples at each approved setting with blur, lighting and field-of-view limits. |
| [Timing](bench_sensor_log.md) | +20 ms correction, +2 ms check residual, 4 and 12 ms paired deltas, sequence 12 absent, two unmatched passes. | Independent pulse residuals, drift, pairing errors and gap counts from the same run. |
| [Healthy baseline](bench_healthy_baseline.md) | Two fit, two tune and two holdout runs. Each setting flagged 0 of 3 healthy windows. The uncovered setting was flagged. | Held-out healthy counts and coverage tied to the verified sensor mount, rates, units and approved conditions. |
| [Split verification](t38_paired_splits.md) | One train, one development and two holdout runs. Freeze and verification agreed. | Independent labels and verified recorded files, followed by [paired scoring](paired_fusion_evaluation_protocol.md). |

Pramit records the review result and any stop or exclusion. Mithun checks
frame identity. Pranav checks alignment and replay. Rohit checks calibration,
recording hashes and grouping. Attach the reviewed evidence index to the
team's handover issue without uploading restricted recordings.
