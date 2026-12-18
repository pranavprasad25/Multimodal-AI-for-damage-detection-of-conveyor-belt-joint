# Dashboard launch and recovery

Use a new checkout, an empty database path and Python 3.11. The demo runs
offline once dependencies are installed. A model file is optional for this
saved replay. Never remove an existing run to get an empty database.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt pytest
.\.venv\Scripts\python -m pip check
.\.venv\Scripts\python -m pytest -q tests/test_dashboard_recovery.py
.\.venv\Scripts\python -m scripts.inspection_api --database outputs/dashboard-demo.sqlite --port 18769
~~~

1. Open [the local dashboard](http://127.0.0.1:18769/). Wait for the empty-run
   message. If the first connection fails during imports, wait for the API
   to respond before retrying. Keep the same port throughout this check.
2. Select **Replay synthetic demo** twice. Expect three new passes followed
   by zero new and three already saved. Choose synthetic `dashboard-demo`,
   joint `joint-07`. Use the pass menu and the alert button to check all
   three rows in the table below.
3. With the page open, stop the server with Ctrl+C and press **Refresh**.
   Confirm the outage message. Restart with the identical database path and
   port. Choose **Retry API connection**. The same three passes must return
   without another submission.
4. Run the recovery test again. It uses temporary storage and its own missing
   model path. For the optional live prediction check, install the
   [hash-verified sensor release](../README.md#predict-an-operating-state) and
   run `python -m pytest -q tests/test_inspection_api.py` in the environment.
   The release test skips when that file is absent.

## Test log · 18 December 2026

A shallow clone of `main` at `97c8a75e1aabe20c1b07c53187d5ca23a016ee6e`
and a fresh environment on Windows with CPython 3.11.18 were used for the
browser check. Clone took 4.74 s and environment setup with cached packages
took 155.89 s. Dependency checks passed. The timed harness called the same
`inspection_api.make_server` as the CLI, bound to loopback on port 18769,
and opened a fresh `outputs/dashboard-demo.sqlite` without weights.

| Check | Observed |
| --- | --- |
| Cold start | An early connection was refused during imports. The server became ready in 25.02 s. |
| Two browser replays | Three new, then three unchanged. Browser action and state checks took about 0.41 s and 0.39 s. |
| Complete, pass-001 | Normal at 92%, no alert, original `samples/belt_sample_1.png` visible. |
| Degraded, pass-002 | **Inspect** selected the warning at 12:00:10 UTC. Valid `sim-sensor-01` score 0.91, vision missing. |
| Unavailable, pass-003 | Both inputs had invalid quality. No usable reading. |
| Invalid submission and missing model | Empty array returned 422. Raw sensor readings without weights returned 503. Three saved events remained. |
| Server restart and Retry | Refresh displayed the outage message. Restart took 2.59 s. Retry restored all three passes and the alert in about 0.36 s. |
| Optional model check | Installed the released SHA-256-verified file outside version control. All 12 API and replay tests passed in 18.41 s. |

The automated test exercises a separate loopback server, confirms exact
event identities and photo bytes after reopening the database, and fails
if a retry writes a duplicate. Browser timings include the observation step
and cannot establish detector latency. A second person's reproduction is
still pending. Record their name, date, commit, environment, pass count,
retry result and any failed step in the handover issue.
