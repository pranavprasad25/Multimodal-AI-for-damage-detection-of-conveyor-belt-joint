# Synchronized Multimodal Replay Input Contract (T24)

`scripts/replay_sync.py` defines the run/pass replay input record contract and matches sensor and vision branch records into version-1 observation events for the T23/T25 fusion rules.

## Replay Input Record Fields

Each candidate record in the input JSON array represents one branch observation:

| Field | Required | Meaning |
| --- | --- | --- |
| `modality` | Yes | `"sensor"` or `"vision"`. |
| `origin` | Yes | `"recorded"` for real synchronized recordings or `"synthetic"` for test fixtures. |
| `dataset_id` | Yes | Non-empty dataset/experiment identifier (prevents accidental cross-dataset joins). |
| `run_id` | Yes | Non-empty operating run identifier. |
| `pass_id` | Yes | Non-empty joint-pass identifier. |
| `joint_id` | Optional | Non-empty joint identifier when available, or `null`. |
| `source_id` | Yes | Non-empty device or stream identifier. |
| `model_version` | Yes | Model checkpoint or fixture version string. |
| `captured_at` | Yes | ISO-8601 timestamp with explicit UTC offset (e.g., `2026-01-01T12:00:04.000Z`). |
| `clock_provenance` | Yes | Object with `clock_mode` (`"shared_clock"` or `"offset_corrected"`), `clock_domain`, and `offset_ms`. |
| `quality` | Yes | `"valid"`, `"unknown"`, or `"invalid"`. |
| `evidence` | When valid | T23 branch evidence payload (`operating_state`, `vibration_anomaly`, or `detections`). |

A record may also supply a non-empty evidence reference using the field evidence_ref.

## Synchronization & Rejection Rules

Aligned capture time is computed as `captured_at + offset_ms`. Two records are paired **only** when:
1. Both share the same `origin`, `dataset_id`, `run_id`, `pass_id`, and `clock_provenance.clock_domain`.
2. If both supply `joint_id`, they match.
3. Exactly one sensor record and one vision record exist for `(origin, dataset_id, run_id, pass_id)`.
4. `abs(sensor_aligned_at - vision_aligned_at) <= tolerance_ms` (default `250.0` ms, configurable via `--tolerance-ms`).

Accidental or invalid joins are rejected and logged in `rejected[]` with explicit reason codes: `unrelated_dataset`, `cross_run`, `cross_pass`, `cross_origin`, `cross_joint`, `mismatched_clock_domain`, `ambiguous_match`, `out_of_tolerance`, and `malformed_record`. Single-branch passes with no partner are emitted as unmatched events (`sensor: null` or `vision: null`) so downstream fusion rules can report degraded data.

## Output Consumed by Fusion Rules

Each emitted item in `events[]` follows the T23/T25 event structure (`schema_version`, `origin`, `run_id`, `joint_id`, `pass_id`, `sensor`, `vision`) plus `sync` metadata (`dataset_id`, `status`, `delta_ms`, `tolerance_ms`, `clock_domain`).

Branch payloads retain the original and aligned capture times, clock provenance, and any evidence reference for offline replay.

## Fixture & Verification

Run the matcher against the bundled fixture covering valid pairs, unmatched input, two unrelated datasets with close timestamps, and out-of-tolerance pairs:

```powershell
python scripts/replay_sync.py tests/fixtures/replay_sync/replay_cases.json --tolerance-ms 250
python -m pytest tests/test_replay_sync.py -v
```
