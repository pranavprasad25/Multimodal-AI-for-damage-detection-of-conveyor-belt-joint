# Photo-to-Crack Prediction Command (T22)

`scripts/predict_crack.py` exposes the trained BeltCrack detector as a single-image CLI command that emits crack bounding boxes, class names, confidence scores, and an optional annotated overlay image.

## Command

```powershell
.\.venv\Scripts\python.exe -m scripts.predict_crack --image path\to\belt_photo.jpg --checkpoint checkpoints/beltcrack-yolo-v1.pt --overlay outputs/crack_overlay.png --json
```

### Options
- `--image`: Path to the input belt photo (required).
- `--checkpoint`: Trained detector checkpoint (`.pt` or `.json`, defaults to `checkpoints/beltcrack-yolo-v1.pt`).
- `--conf`: Confidence threshold from 0 to 1 (default `0.25`).
- `--overlay`: Optional output path distinct from the inputs. Zero detections produce an unannotated output image.
- `--expected-sha256`: Optional expected SHA-256 digest; also verifies against `<checkpoint>.meta.json` when present.
- `--json`: Print structured JSON (`image`, `checkpoint`, `checkpoint_sha256`, `detection_count`, `detections`, `overlay_path`).

## Edge-Case Handling & Verification

| Case | Behavior | Verification |
| --- | --- | --- |
| Crack detected | Returns `class_name: "crack"`, `confidence`, `bbox_xyxy`, and green box overlay | Passed (`tests/test_predict_crack.py`) |
| No detections | Exits `0`, reports `0` detections, writes clean overlay if requested | Passed (`tests/test_predict_crack.py`) |
| Missing / unreadable image | Exits `1` with clear `Error:` message | Passed (`tests/test_predict_crack.py`) |
| Checkpoint checksum or class mismatch | Exits `1` before inference | Passed (`tests/test_predict_crack.py`) |
| Real-image smoke test with trained `BeltCrack14ks` checkpoint | Pending | Blocked on manual ScienceDB staging & training in #91 (`checkpoints/beltcrack-yolo-v1.pt` not yet produced). |
