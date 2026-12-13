# Conveyor Belt Photo Crop Script (T17)

`scripts/crop_belt_image.py` loads a belt photo with OpenCV, crops it to a configurable rectangular region, optionally resizes the cropped image, and saves the result.

## Requirements

- Python 3.11+
- `opencv-python` (or `opencv-python-headless`)

## Verified Sample Run

The bundled PNGs are illustrations for testing the crop commands.

### Sample 1 (crop only)

- **Input path:** `samples/belt_sample_1.png` (640x360)
- **Crop coordinates:** `x=90`, `y=70`, `width=460`, `height=220`
- **Output path:** `outputs/belt_sample_1_cropped.png` (460x220)

Reproducible command:

```bash
python scripts/crop_belt_image.py --input samples/belt_sample_1.png --output outputs/belt_sample_1_cropped.png --x 90 --y 70 --width 460 --height 220
```

### Sample 2 (crop + resize)

- **Input path:** `samples/belt_sample_2.png` (640x360)
- **Crop coordinates:** `x=90`, `y=70`, `width=460`, `height=220`
- **Resize settings:** `320 160` (`width height`, using `cv2.INTER_AREA`)
- **Output path:** `outputs/belt_sample_2_cropped.png` (320x160)

Reproducible command:

```bash
python scripts/crop_belt_image.py --input samples/belt_sample_2.png --output outputs/belt_sample_2_cropped.png --x 90 --y 70 --width 460 --height 220 --resize 320 160
```

### CBCD photo check

The crop command also read three locally staged 1280 × 1040 CBCD images (`Img7275-mediamblur.jpg`, `Img7280-togray.jpg`, and `Img7283-tosepia.jpg`). A crop at `x=320`, `y=260`, `width=640`, `height=520` yielded a readable 320 × 160 output for each image after resizing. See the [dataset inventory](dataset_sources.md) for retrieval and attribution.

## Error Handling

- **Missing or unreadable input:** Exits with status `1` and prints `Error: Input image not found: ...` or `Error: Unreadable or invalid image file: ...` to `stderr`.
- **Invalid or out-of-bounds crop:** Exits with status `1` and prints `Error: Invalid crop parameters ...` (for negative `x`/`y` or non-positive `width`/`height`) or `Error: Out-of-bounds crop region ...` (when `x + width` or `y + height` exceeds image dimensions).

## Tests

Install `pytest` in your Python environment and run this from the repository root.

```bash
python -m pytest tests/test_crop_belt_image.py -v
```
