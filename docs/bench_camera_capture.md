# Bench Camera Capture & Joint Identification Plan (T35)

`scripts/bench_camera_capture.py` defines the bench camera geometry, crop, joint reference-marker/encoder identification, and capture record schema coordinated with [#105](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/105) and [#113](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/pull/113) (`scripts/bench_sensor_log.py`).

## 1. Camera Position, Lighting & Crop

- **Camera position:** Fixed overhead mount perpendicular to the conveyor splice surface, sized for a `640×360` inspection frame.
- **Lighting:** Diffused, flicker-free LED illumination angled to minimize specular glare on the rubber surface and keep motion blur low across approved belt speeds.
- **Defect crop:** `(x=90, y=70, width=460, height=220)` (matching [docs/belt_crop.md](belt_crop.md)) via `scripts/crop_belt_image.py`.
- **Reference marker / encoder separation:** Visual fiducial marker ROI `(x=10, y=10, width=70, height=50)` sits **outside** the defect crop so marker contrast does not interfere with crack detection. An encoder pulse (`--encoder-pass`) can also confirm pass identity.
  - The saved-frame fixture uses a dark left bar and a light right bar on a neutral background. The two bars extend from 10% to 70% of the ROI height with neutral margins above and below. Their median intensities must differ by at least 35 levels. Both sides must differ from the surround, and at least 90% of each sampled region must be uniform within 35/3 levels.
  - The operator supplies the joint ID associated with this marker. A readable pattern confirms marker presence. For encoder fallback, pulse number N maps to `pass-N` with optional leading zeros. A conflicting encoder or a missing operator ID always leaves the joint unknown. An unreadable marker without a matching pulse does the same.
  - The CLI example below uses a supplied joint and matching pulse 1 for `pass-001`. Inspect `identity_reason` for `operator_joint_with_encoder`, `operator_joint_with_marker`, `encoder_pass_mismatch`, `missing_operator_joint` or `unverified_marker`. Low crop sharpness independently sets quality to unknown.

## 2. Capture Record Fields

Each frame records:
- `origin` (`"recorded"` or `"synthetic"`), `dataset_id`, `run_id`, `pass_id`, `joint_id`
- `source_id` (camera ID), `captured_at` (ISO-8601 UTC), `clock_provenance` (`clock_mode`, `clock_domain`, `offset_ms`)
- `frame_ref` (raw frame path) and `evidence_ref` (cropped joint ROI path)
- `crop_box`, `marker_roi`, `marker_status`, `marker_contrast`, `encoder_pass`, `blur_score`, `mean_brightness`, `quality`

## 3. Saved-Frame Demonstration & Bench Status

```powershell
.\.venv\Scripts\python.exe -m scripts.bench_camera_capture --image samples/belt_sample_1.png --crop-out outputs/bench_crop_1.png --record-out outputs/bench_capture_1.json --origin synthetic --dataset-id repo-samples --run-id sample-run-1 --pass-id pass-001 --source-id bench-cam-01 --captured-at 2026-12-15T12:00:00Z --joint-id joint-sample-1 --encoder-pass 1
```

| Check | Status | Notes |
| --- | --- | --- |
| Saved-frame crop, marker readability, unreadable/missing marker fallback, and CLI (`tests/test_bench_camera_capture.py`) | Passed | Verified on synthetic marker frames and `samples/belt_sample_1.png`. |
| Live bench speed, blur, lighting, and FOV limit verification | **Pending** | Waiting for T34 setup plan and approved bench hardware access. |
