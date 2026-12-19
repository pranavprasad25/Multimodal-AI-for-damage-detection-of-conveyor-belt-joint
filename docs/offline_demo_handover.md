# Offline dashboard handover v1.0

Use this checklist for the independent walkthrough in [issue #136](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/136). Follow it from a fresh checkout and a new database. Record what happened in the [evidence log](offline_demo_evidence.md).

## Versioned manifest

| Item | Pinned value |
| --- | --- |
| Demo source revision | `1f3f08adbb37bfa91b84effb0981b6de6d994151` |
| Runtime | Python 3.11, packages from that revision's `requirements.txt`, and a local browser. Install dependencies before going offline. |
| Permitted input | Bundled **synthetic** `tests/fixtures/replay_sync/dashboard_demo.json`, SHA-256 `b1a91942c0a5863796c23e607aad7400d2571c41f0f78fcacd13be242adb096f`. |
| Permitted photo | Bundled belt illustration `samples/belt_sample_1.png`, SHA-256 `c7deabfa897f4b5f7a7b8a42f920b4a6f705c3ae4f648a645660059ed4fb4356`. |
| Optional released checkpoint | [sensor-v1.0.0 release asset](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/releases/download/sensor-v1.0.0/sensor-v1.joblib). Save as `checkpoints/sensor-v1.joblib` outside Git tracking. SHA-256 `09bcda75599b6d38a57159009b57123f3fc81fb45aad69583c56f79129564f3d`. Verify it before using it for fresh sensor predictions. |
| Expected browser screens | Synthetic `dashboard-demo`, joint `joint-07`, pass states and evidence listed below. |
| Replay fallback | The offline CLI replays the same bundled fixture and reads the resulting SQLite file without a running API. |

The browser demo and its recovery checks use saved evidence and an absent checkpoint. For the optional fresh-prediction check, verify the released file with `shasum -a 256 checkpoints/sensor-v1.joblib` on macOS or Linux, or `Get-FileHash checkpoints/sensor-v1.joblib -Algorithm SHA256` in PowerShell. Compare with the manifest, then run `python -m pytest -q tests/test_inspection_api.py` with the project environment active. Record whether this optional check ran. Keep database files and model weights out of Git.

## Operator checklist

### 1. Set up a clean copy

Start in a directory where `sih-handover` does not exist.

```sh
git clone https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint.git sih-handover
cd sih-handover
git checkout --detach 1f3f08adbb37bfa91b84effb0981b6de6d994151
git rev-parse HEAD
```

Create and activate the environment for your shell.

| Shell | Commands |
| --- | --- |
| PowerShell | `py -3.11 -m venv .venv`, then `.\.venv\Scripts\Activate.ps1` |
| macOS/Linux | `python3.11 -m venv .venv`, then `source .venv/bin/activate` |

Run these commands after activation. Use the same environment in each terminal. In PowerShell, you can also call `.\.venv\Scripts\python.exe` directly for each Python command.

```sh
python --version
python -m pip install -r requirements.txt pytest
python -m pip check
python -m pytest -q tests/test_dashboard_recovery.py
python -m scripts.inspection_api --database outputs/dashboard-handover.sqlite --model checkpoints/handover-missing.joblib --port 18769
```

Confirm that both named paths are unused before launch. If either exists, choose a new unused name and use the same paths on restart. Wait for [the loopback dashboard](http://127.0.0.1:18769/) to show the empty-run message. Record setup and startup times.

### 2. Replay and trace the evidence

Click **Replay synthetic demo** twice. The first click should report three new passes. The second should report zero new and three already saved. Select `dashboard-demo` and `joint-07`.

| Pass | Expected screen and evidence |
| --- | --- |
| `pass-001` | **No alert**, **Complete data**. Sensor state Normal at 92%. The saved belt illustration renders and the photo panel says **No crack detected**. |
| `pass-002` | Click **Inspect · pass-002** in Recent alerts. Expect **Inspect**, **Degraded data**, and reasons for a high vibration anomaly and missing camera input. Trace the alert to `sim-sensor-01`, 12:00:10 UTC, valid quality, and score 0.91. |
| `pass-003` | **Insufficient data**, **Unavailable data**. Sensor and vision both show invalid quality. Sensor history marks the gap and the photo panel has no saved photo. |

### 3. Check failed submissions and recovery

In the browser developer console on the dashboard tab, run this snippet. Run it again after restart and compare the three event IDs.

```js
(async () => {
  const post = (body) => fetch("/api/samples", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const [sensor] = await fetch("/dashboard/demo.json").then((response) => response.json());
  delete sensor.evidence;
  sensor.run_id = "handover-missing-model";
  sensor.model_version = "sensor-v1.0.0";
  sensor.readings = { belt_speed_mps: 3.72, motor_temp_c: 57.4, motor_current_a: 248.6 };
  const invalid = await post([]);
  const missing = await post([sensor]);
  const { runs } = await fetch("/api/runs").then((response) => response.json());
  const run = runs.find(({ run_id }) => run_id === "dashboard-demo");
  const { events } = await fetch(`/api/runs/${run.run_key}/events`).then((response) => response.json());
  console.log({
    invalidSubmission: invalid.status,
    missingWeights: missing.status,
    runCount: runs.length,
    passCount: run.pass_count,
    eventIds: events.map(({ event_id }) => event_id),
  });
})();
```

Expect HTTP **422** for the invalid submission and **503** for missing weights, one saved run, and exactly three event IDs. Leave the tab open. Stop the API with Ctrl+C, click **Refresh**, and confirm the API-unavailable message appears. Restart the server using the same command and database. Click **Retry API connection** and confirm the run and the inspection alert return. Replay once more and expect three already saved. Run the snippet again and confirm the event IDs and count match. Record restart time, Retry time, error messages, and any corrections.

### 4. Exercise the command-line fallback

Use a separate unused database path. These commands can run while the API is stopped.

```sh
python -m scripts.inspection_replay run tests/fixtures/replay_sync/dashboard_demo.json --database outputs/handover-fallback.sqlite
python -m scripts.inspection_replay read outputs/handover-fallback.sqlite
```

Expect three ordered events with `no_alert/complete`, `inspect/degraded`, and `insufficient_data/unavailable`. The CLI displays the warning reason and the complete pass's image reference.

### 5. Record the walkthrough

Post the completed operator fields from the [evidence log](offline_demo_evidence.md) in [issue #136](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/136). Include your own confirmation, the exact checkout and environment, timings, actual results, and any instructions you had to correct. Synthetic replay demonstrates the interface and recovery. Final paired bench results depend on T39.
