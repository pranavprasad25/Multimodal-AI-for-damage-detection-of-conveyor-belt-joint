# Sensor v1 clean-clone prediction QA

Issue: [#63 — T16 (1/2), Verify the released sensor model from a clean clone](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/63). This record covers the released inference path only; [#64 — T16 (2/2)](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/64) is the separate training and evaluation reproduction.

## Acceptance reproduction at the issue #63 baseline

### Environment and source

- Baseline commit: `3989aeee4662f9cf90ec2bdd759f77175584e570`
- Checkout: `/private/tmp/sensor-v1-qa-3989` (clean isolated clone, detached at the requested commit)
- OS: macOS 26.6.2 (Build 25G83)
- Architecture: arm64
- Python: 3.11.15
- The existing checkout at `/Users/ashmit/sih` was not used or modified.

The isolated clone and checkout commands were:

```bash
git clone --no-checkout /private/tmp/sensor-v1-qa /private/tmp/sensor-v1-qa-3989
git -C /private/tmp/sensor-v1-qa-3989 checkout --detach 3989aeee4662f9cf90ec2bdd759f77175584e570
```

### Environment setup and dependency check

Commands run in the fresh environment:

```bash
python3.11 -m venv .venv
./.venv/bin/python --version
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m pip check
```

Python reported `Python 3.11.15`. The pinned dependencies installed at the versions in `requirements.txt`: numpy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, joblib 1.5.2, and opencv-python-headless 4.12.0.88. `pip check` reported `No broken requirements found.`

### Released checkpoint

The initial download stalled without transferring data. The retry with a timeout completed:

```bash
mkdir -p checkpoints
curl --connect-timeout 10 --max-time 60 --retry 1 -fL https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/releases/download/sensor-v1.0.0/sensor-v1.joblib -o checkpoints/sensor-v1.joblib
shasum -a 256 checkpoints/sensor-v1.joblib
```

Observed SHA-256: `09bcda75599b6d38a57159009b57123f3fc81fb45aad69583c56f79129564f3d` (matches the expected release checksum).

### CSV absence

The checkout scan, excluding `.venv` and `.git`, found no `*.csv` files. The expected sibling `../SIH26008-datasets` directory was absent. No raw CSV was downloaded or copied into the checkout.

### Predictions

Both modes used these same readings: belt speed 3.72 m/s, motor temperature 57.4 °C, and motor current 248.6 A.

The named-flag command completed with:

```text
$ ./.venv/bin/python -m scripts.sensor_model predict --belt-speed-mps 3.72 --motor-temp-c 57.4 --motor-current-a 248.6
Predicted operating state: belt_break
```

The interactive command and terminal output were:

```text
$ ./.venv/bin/python -m scripts.sensor_model predict
Belt speed (m/s): 3.72
57.4
248.6
Motor temperature (°C): Motor current (A): Predicted operating state: belt_break
```

The interactive prompts and echoed readings appear on combined lines in the captured PTY output; both modes predicted `belt_break`.

### Setup failures and corrections

- The first unprivileged `./.venv/bin/python -m pip install -r requirements.txt` could not resolve `pypi.org`. That command was repeated with approved network access in this clean clone and succeeded; `./.venv/bin/python -m pip check` then passed.
- The first checkpoint `curl -fL ...` download stalled with zero bytes transferred. It was stopped and repeated using the timeout/retry command shown above; that download completed and its hash matched.
- The first named-flag prediction process appeared stalled while importing scikit-learn and was interrupted. The check `./.venv/bin/python -c 'import sklearn; print(sklearn.__version__)'` completed with `1.7.2`; rerunning the named-flag command succeeded. The subsequent interactive command also succeeded. No model or environment code was changed.

## Previous reproduction at the requested b226 baseline

The following evidence from the earlier QA run is retained unchanged. That run used commit `b2263442db36f11dcc468aaa94573299e4b59d26`, as initially requested before the linked issue baseline was checked. Issue #63 links the baseline used above (`3989aeee4662f9cf90ec2bdd759f77175584e570`). The earlier b2263442 commit is an ancestor of 3989aeee and is five commits behind it.

## Environment and source

- Baseline commit: `b2263442db36f11dcc468aaa94573299e4b59d26`
- Baseline note: issue #63 links its “current baseline” to `3989aeee4662f9cf90ec2bdd759f77175584e570`. This earlier reproduction used `b2263442db36f11dcc468aaa94573299e4b59d26`, which is an ancestor five commits behind the issue-linked baseline.
- Checkout used for the reproduction: `/private/tmp/sensor-v1-qa` (isolated clone, detached at the baseline commit)
- OS: macOS 26.6.2 (Build 25G83)
- Architecture: arm64
- Python: 3.11.15
- Original working tree: `/Users/ashmit/sih`; its pre-run status was `M TODO.md`, `M scripts/sensor_model.py`, and untracked `docs/manual_input_validation.md`, `sih.code-workspace`, `tests/test_sensor_manual_input.py`.
- Post-run verification: the original working tree remained at `b2263442db36f11dcc468aaa94573299e4b59d26` with the same modified and untracked files; no files there were changed by this QA work.

## Environment setup and dependency check

Commands run from the clean clone:

```bash
python3.11 -m venv .venv
./.venv/bin/python --version
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m pip check
```

Python reported `Python 3.11.15`. Pinned dependencies installed from `requirements.txt`:

- numpy 2.2.6
- pandas 2.3.3
- scikit-learn 1.7.2
- joblib 1.5.2
- opencv-python-headless 4.12.0.88

`pip check` output: `No broken requirements found.`

## Released checkpoint

Command:

```bash
mkdir -p checkpoints
curl -fL https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/releases/download/sensor-v1.0.0/sensor-v1.joblib -o checkpoints/sensor-v1.joblib
shasum -a 256 checkpoints/sensor-v1.joblib
```

Observed SHA-256:

`09bcda75599b6d38a57159009b57123f3fc81fb45aad69583c56f79129564f3d`

This matches the expected release checksum.

## CSV absence

The checkout scan, excluding `.venv` and `.git`, found no `*.csv` files. The expected sibling dataset directory `../SIH26008-datasets` was also absent. No raw CSV was downloaded or copied into the checkout; predictions ran using only the released checkpoint.

## Prediction inputs and outputs

The same fresh readings were supplied to both modes:

- Belt speed: 3.72 m/s
- Motor temperature: 57.4 °C
- Motor current: 248.6 A

Interactive command and complete observed terminal exchange:

```text
$ ./.venv/bin/python -m scripts.sensor_model predict
Belt speed (m/s): 3.72
Motor temperature (°C): 57.4
Motor current (A): 248.6
Predicted operating state: belt_break
```

Named-flag command and complete output:

```text
$ ./.venv/bin/python -m scripts.sensor_model predict --belt-speed-mps 3.72 --motor-temp-c 57.4 --motor-current-a 248.6
Predicted operating state: belt_break
```

Both modes predicted `belt_break`.

## Failures and corrections

- The initial command, `git clone --no-checkout https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint.git /private/tmp/sensor-v1-qa`, failed because network DNS resolution was unavailable. The requested commit was present in the local repository. The corrected clean-clone commands completed successfully:

  ```bash
  git clone --no-checkout /Users/ashmit/sih /private/tmp/sensor-v1-qa
  git -C /private/tmp/sensor-v1-qa checkout --detach b2263442db36f11dcc468aaa94573299e4b59d26
  ```

  No uncommitted files from the original working tree were copied.
- The first `./.venv/bin/python -m pip install -r requirements.txt` could not resolve `pypi.org`. That same command was repeated with approved network access and succeeded; no dependency versions were changed.
- The first named-flag prediction process appeared stalled during the scikit-learn import and was interrupted. The import check `./.venv/bin/python -c 'import sklearn; print(sklearn.__version__)'` completed and reported `1.7.2`. The named-flag command shown above was repeated successfully, followed by the interactive prediction shown above. No code or environment changes were made in response.

## Training reproduction (issue #64)

This section extends the clean-clone record for [issue #64 — T16 (2/2), Reproduce preparation, training and evaluation from scratch](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/64). It used the same baseline, `3989aeee4662f9cf90ec2bdd759f77175584e570`, in `/private/tmp/sensor-v1-qa-3989`, with the Python 3.11.15 environment described above.

### Source data and split

The original linked Figshare CSV was saved outside the clone at `/private/tmp/SIH26000-datasets/sensor/coal-mine-conveyor/dataset.csv`. Its MD5 was `73e76d398eed7383bc34a7ca2f32b17b`, matching Figshare v1. No raw CSV was placed in the repository.

Commands from the clone root:

```bash
./.venv/bin/python scripts/prepare_sensor_data.py --verify-checksum --seed 42 --test-size 0.2
```

Observed output:

```text
Prepared 150/150 rows (rejected: 0) from /private/tmp/SIH26000-datasets/sensor/coal-mine-conveyor/dataset.csv [md5=73e76d398eed7383bc34a7ca2f32b17b]
Saved stratified split (seed=42, train=120, test=30, shared_row_ids=0) to /private/tmp/sensor-v1-qa-3989/data/processed
```

The split contains 24 training and 6 test rows per class. The default path on a fresh clone is `../SIH26008-datasets/sensor/coal-mine-conveyor/dataset.csv`. For a custom root such as the recorded `/private/tmp/SIH26000-datasets`, set `CONVEYOR_DATA_DIR` to that root before running the preparation command. The complete example below sets it explicitly.

### Rebuilt model and fresh-reading prediction

Training wrote to `checkpoints/sensor-v1-rebuilt.joblib`, leaving the official release at `checkpoints/sensor-v1.joblib` untouched.

```bash
./.venv/bin/python -m scripts.sensor_model train --data-dir data/processed --model checkpoints/sensor-v1-rebuilt.joblib
```

Observed training results:

```text
Saved checkpoints/sensor-v1-rebuilt.joblib (train=120, test=30)
Random forest: correct=29, accuracy=0.9666666666666667, macro_f1=0.9664335664335665
Majority class: correct=6, accuracy=0.2, macro_f1=0.06666666666666667
```

The rebuilt checkpoint SHA-256 is `edc4efc3206fb19d62e69553820caa0de64a324aedd2a472a034c2fd51bb5ee3`. The official release checkpoint SHA-256 remains `09bcda75599b6d38a57159009b57123f3fc81fb45aad69583c56f79129564f3d`.

Manual inference against the rebuilt checkpoint used the same fresh readings as issue #63:

```bash
./.venv/bin/python -m scripts.sensor_model predict --model checkpoints/sensor-v1-rebuilt.joblib --belt-speed-mps 3.72 --motor-temp-c 57.4 --motor-current-a 248.6
```

Output: `Predicted operating state: belt_break`, matching the released checkpoint’s prediction from the first issue.

### Frozen-holdout evaluation of the official release

The evaluator was run against the official release asset (not the rebuilt checkpoint), and validated its SHA-256 before reporting results:

```bash
./.venv/bin/python -m scripts.evaluate_sensor --model checkpoints/sensor-v1.joblib --data-dir data/processed
```

It confirmed the source MD5, seed `42`, 120 training rows and 30 test rows. The split hashes were `train.csv`: `c5d7823ee97b568ea60a7e6fb0844c6d616bf3d4e2a7e41c3212cddf15f2adb1`; `test.csv`: `10ba53517c9aa18c6590523279fd7759df7a14cca6f5f3b4cd68bd1a06842050`.

| Evaluated model | Correct | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Official released Random Forest | 29/30 | 96.7% | 0.9664 |
| Majority-class baseline | 6/30 | 20.0% | 0.0667 |

There are no metric differences from [the existing sensor-v1 report](sensor_v1_evaluation.md): the official forest and the rebuild each scored 29/30 with macro F1 0.9664, and the majority baseline scored 6/30 with macro F1 0.0667. The official forest missed source row 32 (`misalignment` predicted as `normal`), while the majority baseline predicted `belt_break` for all rows. The rebuilt checkpoint remains a separate file and was not substituted for the official asset in the frozen-holdout evaluator.

### Repeat the complete flow

On another macOS or Linux machine, create a fresh Python 3.11 environment and install the pinned dependencies as recorded in the first section. From the repository root, set a local dataset root and run this sequence (replace the example path):

```bash
export CONVEYOR_DATA_DIR="/path/to/SIH26008-datasets"
mkdir -p "$CONVEYOR_DATA_DIR/sensor/coal-mine-conveyor" checkpoints
curl -fL https://ndownloader.figshare.com/files/35203396 -o "$CONVEYOR_DATA_DIR/sensor/coal-mine-conveyor/dataset.csv"
md5 "$CONVEYOR_DATA_DIR/sensor/coal-mine-conveyor/dataset.csv"
curl -fL https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/releases/download/sensor-v1.0.0/sensor-v1.joblib -o checkpoints/sensor-v1.joblib
shasum -a 256 checkpoints/sensor-v1.joblib
./.venv/bin/python scripts/prepare_sensor_data.py --verify-checksum --seed 42 --test-size 0.2
./.venv/bin/python -m scripts.sensor_model train --data-dir data/processed --model checkpoints/sensor-v1-rebuilt.joblib
./.venv/bin/python -m scripts.sensor_model predict --model checkpoints/sensor-v1-rebuilt.joblib --belt-speed-mps 3.72 --motor-temp-c 57.4 --motor-current-a 248.6
./.venv/bin/python -m scripts.evaluate_sensor --model checkpoints/sensor-v1.joblib --data-dir data/processed
```

The MD5 and official checkpoint SHA-256 should match the values recorded above. On Linux, use `md5sum` in place of macOS `md5`. The generated split and both checkpoints stay in ignored local paths; neither the raw CSV nor rebuilt checkpoint is committed.
