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
