# Photo Detection Replay Export (T22 / T28)

`scripts/export_photo_replay.py` bridges the photo prediction command ([scripts/predict_crack.py](../scripts/predict_crack.py), #102) and the synchronized replay input contract ([scripts/replay_sync.py](../scripts/replay_sync.py), #80).

## Coordinate & Metadata Mapping

- **Boxes:** Pixel `[x1, y1, x2, y2]` detections are normalized by `(img_w, img_h)` into `[0, 1]` replay coordinates `[nx1, ny1, nx2, ny2]` with `nx1 < nx2` and `ny1 < ny2`.
- **Required provenance:** `modality="vision"`, explicit `origin` (`"recorded"` or `"synthetic"`), `dataset_id`, `run_id`, `pass_id`, optional `joint_id`, `source_id`, `model_version` (defaults to `<checkpoint_stem>@<sha256[:12]>`), UTC `captured_at`, `clock_provenance`, `quality`, and `evidence_ref` for the original image. The optional overlay stays separate so the dashboard draws each box once.

## Dashboard example

From the project root, run `python -m scripts.inspection_api --database outputs/photos.sqlite --evidence-root samples`. In a second PowerShell terminal use this synthetic example. The fixture is a deterministic smoke predictor.

```powershell
.\.venv\Scripts\python.exe -m scripts.export_photo_replay `
  --image samples/belt_sample_1.png --evidence-root samples `
  --checkpoint tests/fixtures/photo_fixture.json --conf 0.05 `
  --origin synthetic `
  --dataset-id dashboard-photo-demo `
  --run-id run-01 `
  --pass-id pass-001 `
  --source-id bench-cam-01 `
  --captured-at 2026-12-15T12:00:00Z `
  --overlay outputs/crack_overlay.png `
  --output outputs/vision_replay.json

Invoke-RestMethod http://127.0.0.1:8765/api/samples -Method Post -ContentType application/json -InFile outputs/vision_replay.json
```

Open http://127.0.0.1:8765/ and select run-01 and pass-001. The photo panel uses the original PNG, displays one box as the panel resizes, and reports the missing sensor. For an empty result, change the pass ID and set `--conf 1`. A missing file leaves the saved detection details visible.

Use the same named `--evidence-root` for export and serving. References include the directory name and any subdirectory, for example `photos/run-01/frame.png`. Export defaults to the bundled samples directory for its images and otherwise the original image's parent. For relocated images, `--evidence-ref` can explicitly name the original's new location within the API root.

## Verification

- `tests/test_export_photo_replay.py` verifies pixel-to-normalized box conversion, explicit `"synthetic"` and `"recorded"` origins, UTC timestamp validation, and end-to-end acceptance by `scripts.inspection_replay.replay()` with absent sensor input (`sensor: null`).
- Real-checkpoint verification remains tracked separately under #91 and #93.
