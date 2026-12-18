# Paired fusion evaluation protocol (T27)

Protocol for [issue #76](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/76). The comparison measures inspection alerts on synchronized bench runs. Paired performance and any improvement from fusion are pending real paired recordings. The [sensor CSV evaluation](sensor_v1_evaluation.md) and [BeltCrack sequence splits](vision_splits.md) provide separate branch evidence. They have no shared joint-pass history and cannot supply the paired holdout. Use the synthetic example to check the counting rules.

## Shared holdout

- Assign whole acquisition runs to training/calibration, development, or holdout before tuning. A run is a continuous capture under one recorded setup. Keep adjacent frames, overlapping sensor windows, and every repeat pass in that run together because they share physical conditions and time history. Group runs into a single split when they share a specimen, an uninterrupted recording session, or another source of near-duplicate evidence. Record the grouping and exclusions in a frozen manifest. If a single rig is used throughout, limit conclusions to that rig and the tested conditions.
- Include independently labeled healthy operating time and lab-approved known-condition events. Cover the intended speed/load settings, supported joint conditions, and observable input loss. Record what is missing and why. Keep unknown ground truth distinct from healthy time and mark planned fault proxies explicitly.
- Freeze the holdout IDs, annotations, split groups, scoring windows, synchronization tolerances, quality gates, alert thresholds, persistence/rearm rules, checkpoints, and replay settings before scoring. Use development runs for those choices. Keep the holdout untouched when selecting models and rules.
- Replay the same held-out runs in order for sensor-only, vision-only, and fusion. Use the same checkpoints and preprocessing for each branch wherever it is enabled. Give each arm the same causal joint-pass and timing metadata available at runtime. Mask the unused modality for each single-branch arm and preserve actual input loss in every enabled stream. Freeze and document each arm's alert policy and reset its state at each run boundary. Keep all three arms on the same event and operating-time denominators.

## Evidence to capture and freeze

Use the shipped [T21 vision report](vision_evaluation.md), [T24 replay contract](replay_sync_contract.md), and [T25 inspection contract](inspection_fusion.md). Keep the evaluation manifest, reference labels, and timing trace alongside those artifacts.

| Record | Required evidence |
| --- | --- |
| Run manifest | Run ID, split and group IDs, rig and specimen IDs, setup and speed/load, capture and label versions, source paths and hashes, and real or synthetic provenance. Include the approved operating intervals, downtime, and intervals with unknown ground truth or unusable reference timing. |
| Pass reference and labels | Independently observed pass IDs, pass times and known joint IDs. For each target inspection event, retain an event ID, run ID, eligible reference pass IDs, acceptance window, true joint or unknown, and label evidence. Record an independently observed bench endpoint and its timestamp when defined. Multiple observations of the same episode share one event ID. Keep label adjudication and changes versioned. |
| Sensor and video records | Device IDs, source times, logger arrival times, sequence numbers, sensor channels and units, image/frame references, and reference markers or encoder events. Record clock offsets and drift, alignment residuals, dropped or stale inputs, and applicable quality flags. Link only observations from the same run and reference pass within the frozen synchronization tolerance. |
| Replay configuration and trace | Capture the code revision, model and config IDs/hashes, arm, runtime/hardware, replay pacing, decision pass or window anchor, availability and quality for both inputs, evidence IDs, alert or degraded status, reported joint or unknown, and alert transition and emission times. Keep ground-truth fields out of model input. |

### Shipped field mapping

| Source | Fields used in the paired evaluation |
| --- | --- |
| T21 vision evaluation report | Freeze `dataset_version`, `checkpoint_sha256`, `class_name`, `test_sequences`, `test_image_count`, `conf_threshold`, and `iou_threshold` with the report reference. `class_name` is `crack`. The report's `metrics` describe offline detection on BeltCrack. Paired evaluation instead consumes per-pass `vision.evidence.detections` with `label`, `confidence`, and normalized `box`. Record the runtime detector configuration separately from the T21 report settings. |
| T24 source records and replay output | Join for scoring with `origin`, `dataset_id`, `run_id`, and `pass_id`. Retain input `modality`, `source_id`, `model_version`, `captured_at`, `clock_provenance`, `quality`, and `evidence`. In `events[]`, `dataset_id` moves to `sync.dataset_id`. Preserve `sync.status`, `sync.delta_ms` when present, `sync.tolerance_ms`, `sync.clock_domain`, and the separate `rejected[]` records. An unmatched event has one `null` branch. Reconcile all expected reference passes against the replay output so a rejected or absent record cannot silently remove a pass from scoring. |
| T25 inspection result | Store `schema_version`, `policy_version`, `max_age_seconds`, `evaluated_at`, `status`, `data_status`, `reasons`, `previous_sensor`, and each branch's `availability`, `status`, `reason`, and `reading`. Carry `sync.dataset_id` from T24 in the evaluation trace because T25 does not echo it. The output `joint_id` echoes the input. Only give the model a runtime joint ID if it is causally available to that arm, and keep the independent true joint in the labels. If the output ID comes from a shared runtime marker, describe the result as joint attribution using that marker. |

The matcher computes `aligned_at` from `captured_at` and `clock_provenance.offset_ms`. It retains all three fields. The [offline replay command](inspection_replay.md) sets `evaluated_at` to the latest `aligned_at` for the pass. The inspection rules use `aligned_at` for freshness and persistence when it is present. Pass the matched records through with both timestamps intact. Replay keeps persistence history within the same origin, dataset, run, clock domain, and joint.

Use `status` of `inspect` or `priority_inspection` as the draft alert threshold, and freeze any change before scoring. Track per-branch `availability` for each arm and record deliberate masking separately from input loss. Under the single-branch arms, `data_status: degraded` is expected when their enabled branch is available. If there is no event or no evaluable evidence on a reference pass, retain a trace row as an abstention. T25 can return `insufficient_data` when no branch is usable. Store episode transitions separately because the T25 result describes a single observation. For the draft counting policy, a transition from below threshold to either alert status opens an episode. Rearm at the next below-threshold evaluated result. An abstention emits no alert and leaves the episode state unchanged. Reset at the start of each run.

Use seconds on one run-relative reference clock for evaluation and retain the raw device timestamps. To measure latency, record when the decision was scheduled to begin and when the alert reached the evaluation output boundary on the same monotonic runtime clock. The scheduled start corresponds to the reference pass becoming eligible for processing, even if an enabled modality is missing. Hold hardware, pacing, output boundary, and warm-up policy constant across arms. To measure lead time, map actual alert emission onto the run clock using a real-time-paced replay or bench trace with documented clock mapping. If that mapping is unavailable, report lead time as unavailable.

Capture scheduled decision start, actual alert emission, and the independent bench endpoint in the evaluation trace and labels. T25's `evaluated_at` is the reference time used for evidence freshness. It cannot substitute for measured emission or latency logging.

## Scoring rules

1. Build shared scorable operating intervals from approved running time with known ground truth and valid reference timing. Use half-open intervals `[start, end)` and sum their union per run. Exclude stops and unscorable intervals for every arm, and log their duration and excluded events. Keep scorable time during missing, stale, invalid, or deliberately masked model inputs. Those cases still have independent ground truth. Label the available, degraded, or abstained state for each arm and report counts for those cases.
2. Before examining model outputs, define what warrants an inspection alert, which reference passes are eligible for each event, and its half-open alert window. An early alert can match only if its pass and emission time fall in that event's frozen window. Resolve ambiguous overlapping labels before freezing the manifest so each eligible pass and alert time combination can match at most one event. Exclude events whose full acceptance window cannot be scored and report why. An unknown true joint can still have a known event and reference pass. An optional endpoint marks a predefined, independently observed bench condition, such as a recorded inspection criterion.
3. Count the start of each emitted inspection alert episode. Use the frozen persistence and rearm policy to collapse repeated reports while the alert stays active. A degraded-data or abstain message alone contributes no alert. Score episode starts in scorable operating time, ordered by emission time and then stable alert ID. Match the first eligible start to each event using run, independent decision-pass anchor, and the acceptance window. The predicted joint ID is evaluated separately. Any remaining start in scorable time counts as a false alert, including a rearmed duplicate, an unlinked alert, or a late alert outside the frozen window. List unmatched starts by reason and count alerts outside scorable time separately.

| Metric | Computation for each arm |
| --- | --- |
| Event recall | Matched events ÷ all scorable target events. An eligible event with no alert is a miss, including when an arm abstains or has missing input. Count each event once. |
| False alerts per operating hour | Unmatched alert starts in scorable operating time ÷ (scorable operating seconds ÷ 3,600). Include all scorable operating time, including time during target events. |
| Correct joint identification | Matched events whose first matched alert reports the true joint ÷ all scorable events with a known true joint. A missed event, wrong joint, or missing predicted joint contributes zero. Also report correct joints ÷ matched events with a known true joint to show localization among detections. |
| Alert latency | For each matched event, subtract the matched alert's scheduled decision start from its emission time on the runtime clock. Report median, sample count, and fraction of scorable target events with a valid measurement. Keep misses and alerts with missing or invalid timing out of the latency distribution and count them separately. |
| Lead time | For each matched event with a predefined observed endpoint and valid shared timing, subtract first matched alert emission from endpoint time on the run clock. Positive values are early, zero is at the endpoint, and negative values are late when the acceptance window allows them. Report signed median, count with measured lead time ÷ all scorable events with an observed endpoint, and early alerts ÷ that same denominator. Report misses and unavailable timing separately. |

Report zero-denominator metrics as `N/A` with the underlying counts. Publish per-run and pooled counts, input availability by arm and condition, and paired differences for fusion versus each baseline. Compare differences for the same events and runs. If there are enough independent groups for uncertainty intervals, resample whole groups together across all arms. Report the individual run results and sample sizes when there are too few groups for a useful interval.

## Worked synthetic example

Runs A and B each contribute 3,600 scorable seconds and contain one target event. The two events have known joints and observed endpoints. All times in this example are seconds relative to the named run. At B's target pass the camera is missing and the sensor is available. The example uses one observation per pass and contains no other alert starts.

| Event | Run and eligible pass | Window | True joint | Endpoint |
| --- | --- | --- | --- | ---: |
| E1 | A / P1 | `[100, 110)` | J1 | 108 |
| E2 | B / P2 | `[200, 210)` | J2 | 208 |

| Arm | Run and decision pass | Decision start | Alert emission | Reported joint | Outcome |
| --- | --- | ---: | ---: | --- | --- |
| Sensor-only | A / P1 | 101 | 103 | J9 | Matches E1 with wrong joint |
| Sensor-only | B / P3 | 299 | 300 | J2 | False alert during healthy operation |
| Vision-only | A / P1 | 101 | 104 | J1 | Matches E1 |
| Vision-only | B / P2 | 205 | — | — | Abstains. E2 is missed. |
| Fusion | A / P1 | 101 | 102 | J1 | Matches E1 |
| Fusion | B / P2 | 205 | 209 | Unknown | Matches E2 through sensor evidence in degraded mode |

| Metric | Sensor-only | Vision-only | Fusion |
| --- | --- | --- | --- |
| Recall | 1/2 | 1/2 | 2/2 |
| False alerts per operating hour | 1/2 h = 0.5/h | 0/2 h = 0/h | 0/2 h = 0/h |
| Correct joint identification | 0/2 overall, 0/1 among matches | 1/2 overall, 1/1 among matches | 1/2 overall, 1/2 among matches |
| Alert latency | 2 s median, 1/2 measured | 3 s median, 1/2 measured | 2.5 s median from 1 s and 4 s, 2/2 measured |
| Lead time | +5 s median, 1/2 measured, 1/2 early | +4 s median, 1/2 measured, 1/2 early | +2.5 s median from +6 s and −1 s, 2/2 measured, 1/2 early |

## Run the offline comparison

Run these commands from the repository root. PowerShell's UTF-8 output
preserves the saved report for reuse. Repeating the first command against
the same database leaves the four existing events unchanged.

~~~powershell
python -m scripts.capture_replay tests/fixtures/bench_sensor_log.json tests/fixtures/capture_predictions.json --database outputs/capture-demo.sqlite | Out-File -Encoding utf8 outputs/capture-demo.json
python -m scripts.evaluate_paired tests/fixtures/paired_holdout.json outputs/capture-demo.json --output outputs/paired-report.json
python -m pytest -q tests/test_paired_scoring.py
~~~

The worked A/B example above tests scoring from specified arm outcomes
(`test_protocol_worked_example`). The commands also exercise the actual
inspection policy on a separate four-pass **synthetic** capture. It has two
targets, including one with invalid sensor input and no camera. The nine
healthy seconds and twelve operating seconds are identical across arms.
All timestamps below are simulated. These results provide no performance
estimate for the bench.

| Arm | Matched | Abstentions | Healthy false starts | Correct known joint | Median latency (coverage) | Median lead (coverage) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sensor | 1/2 | 2/4 | 0/9 s | 1/1 | 0.25 s (1/2) | +0.50 s (1/1) |
| Vision | 0/2 | 1/4 | 0/9 s | 0/1 | N/A (0/2) | N/A (0/1) |
| Fusion | 1/2 | 1/4 | 0/9 s | 1/1 | 0.50 s (1/2) | +0.25 s (1/1) |

### Inputs and audit trail

Use the [version 1 scoring manifest](../tests/fixtures/paired_holdout.json)
as the holdout-only projection of the [T38 split](t38_paired_splits.md).
The standalone synthetic example is available without a full split. For
recorded inputs, pass both `--split-manifest <source.json>` and
`--frozen-split <frozen.json>` to the scoring command. It rechecks source
files, grouping and every frozen run before replay. Use the frozen
`split_sha256` at the top of the projection, include every holdout ID exactly
once and copy each run's `session_id`, `specimen_id` and `label_sha256`.
Keep the independently reviewed annotations, clock mapping and checkpoint
hashes with these files. Verification can detect changes to the referenced
files. A reviewer must still confirm that the reference passes and windows
were transcribed correctly and that the holdout was kept out of tuning.

- Supply one or more saved capture reports or JSON arrays of branch records.
  The scorer verifies the origin, dataset, holdout run and reference pass IDs
  and each modality's model version against `checkpoints`. A capture-only
  record with unavailable quality is allowed. Each `records_sha256` covers
  that run's ordered input records using the compact, sorted-key JSON from
  `scripts.evaluate_paired.records_hash`. Freeze it before evaluation.
  Rejected capture matches remain in the report. A run with no usable
  records still needs a pass list and the digest of its empty array.
- For each run supply the group, operating condition, reference passes in
  time order, independently marked healthy and operating intervals,
  exclusions, and target events. Times are in seconds. The scorer removes
  excluded time from both unions. It counts unmatched episode starts in
  healthy time for the healthy-hour rate and all unmatched scorable starts
  for the operating-hour rate. A zero denominator produces JSON null.
- Pass timing is keyed by arm. An episode start needs `emission_s` on the
  run clock. The scorer stops if it cannot place the alert in a window.
  Latency needs a monotonic `scheduled_s` and `delivered_s` pair. Lead time
  additionally requires a named endpoint, `endpoint_s` and a verified
  `clock_mapping` with a source. No timing is inferred from replay freshness.
  Keep labels, endpoint and timing fields out of the branch prediction files.
- The JSON report includes the command, source and input SHA-256 hashes,
  checkpoints, frozen policy settings, trace rows and reasons, masked and
  missing branches, exclusions, per-run and pooled counts, condition summaries
  and paired rate differences. Medians use all measured matches. The two
  synthetic examples are too small for uncertainty estimates.

## Before reporting bench performance

Record the actual locked vision checkpoint and T21 report once the real unseen-sequence evaluation is available. Before scoring, freeze the alert policy and attach the T38 paired-run manifest and independent labels. Retain the T39 traces and per-run counts. Until those artifacts exist, the paired comparison remains pending.
