# Photo Detection Replay Export (T22 / T28)

`scripts/export_photo_replay.py` bridges the photo prediction command ([scripts/predict_crack.py](../scripts/predict_crack.py), #102) and the synchronized replay input contract ([scripts/replay_sync.py](../scripts/replay_sync.py), #80).

## Coordinate & Metadata Mapping

- **Boxes:** Pixel `[x1, y1, x2, y2]` detections are normalized by `(img_w, img_h)` into `[0, 1]` replay coordinates `[nx1, ny1, nx2, ny2]` with `nx1 < nx2` and `ny1 < ny2`.
- **Required provenance:** `modality="vision"`, explicit `origin` (`"recorded"` or `"synthetic"`), `dataset_id`, `run_id`, `pass_id`, optional `joint_id`, `source_id`, `model_version` (defaults to `<checkpoint_stem>@<sha256[:12]>`), UTC `captured_at`, `clock_provenance` (`clock_mode`, `clock_domain`, `offset_ms`), `quality`, and `evidence_ref` (overlay path if generated, else input image path).

## Usage

```powershell
.\.venv\Scripts\python.exe -m scripts.export_photo_replay `
  --image path\to\belt_photo.jpg `
  --checkpoint checkpoints/beltcrack-yolo-v1.pt `
  --origin recorded `
  --dataset-id beltcrack-14ks `
  --run-id run-01 `
  --pass-id pass-001 `
  --source-id bench-cam-01 `
  --captured-at 2026-12-15T12:00:00Z `
  --overlay outputs/crack_overlay.png `
  --output outputs/vision_replay.json

.\.venv\Scripts\python.exe -m scripts.inspection_replay run outputs/vision_replay.json
```

## Verification

- `tests/test_export_photo_replay.py` verifies pixel-to-normalized box conversion, explicit `"synthetic"` and `"recorded"` origins, UTC timestamp validation, and end-to-end acceptance by `scripts.inspection_replay.replay()` with absent sensor input (`sensor: null`).
- Real-checkpoint verification remains tracked separately under #91 and #93.
