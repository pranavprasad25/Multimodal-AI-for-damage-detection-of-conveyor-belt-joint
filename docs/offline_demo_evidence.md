# Offline demo evidence log

| Record | Evidence |
| --- | --- |
| Handover | [Offline dashboard handover v1.0](offline_demo_handover.md) |
| Tracking | [Independent walkthrough and packaging, #136](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/136) |
| Prior rehearsal | [Windows clean-checkout log](dashboard_recovery.md#test-log--18-december-2026) and [merged recovery work, #135](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/pull/135) |
| CI | [Passing recovery PR check](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/actions/runs/50220616843/job/154886987624) and [passing CI at the pinned demo revision](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/actions/runs/50221603149) |
| Teammate request | [Checklist posted on #136](https://github.com/pranavprasad25/Multimodal-AI-for-damage-detection-of-conveyor-belt-joint/issues/136#issuecomment-7866271786) |

## Automated clean-checkout check

Codex ran the recovery test and command-line fallback from a fresh local clone of `1f3f08adbb37bfa91b84effb0981b6de6d994151` on macOS 26.6.2, Apple Silicon, with Python 3.11.15 and new SQLite files. The local clone took 0.19 s, environment creation took 3.00 s, and dependency installation took 160.37 s. `pip check` passed.

`python -m pytest -q tests/test_dashboard_recovery.py` passed in 55.07 s, including cold imports. It verified the saved photo and alert evidence, invalid submission and missing-model handling, and identical events after repeat and server restart. The offline CLI wrote and read back exactly three events, with zero replay rejections. The earlier Windows log records the browser Refresh and Retry checks. The optional released checkpoint was absent in this macOS check.

## Independent operator record

**Pending teammate walkthrough and confirmation.** A prior rehearsal and an automated check provide supporting evidence. The teammate should run only the handover checklist on a separate checkout with a new database and report their own observations.

| Field | Operator entry |
| --- | --- |
| Operator and date/time zone | Pending |
| Checkout SHA, OS, architecture, Python version, browser version | Pending |
| Fresh checkout and new database path | Pending |
| Clone, dependency setup, startup, replay, restart and Retry timings | Pending, record elapsed seconds |
| Actual result for initial replay and repeat | Pending, include inserted and unchanged counts |
| Complete pass and photo | Pending, include pass ID and what rendered |
| Inspect alert and sensor evidence | Pending, include pass ID, capture time, quality, score, reason, and camera availability |
| Unavailable pass | Pending, include pass ID and both branch states |
| Invalid submission and missing weights | Pending, include HTTP statuses |
| Shutdown, Refresh, restart and Retry | Pending, include outage message, final event count, and whether all three event IDs matched |
| Offline fallback | Pending, include event count and decisions |
| Corrections or blockers | Pending, include the failed step, exact message, and what changed |
| Operator confirmation | Pending, post a signed or attributed statement in #136 confirming which checks passed and whether anyone intervened |

T40 measured results remain pending [T39](../TODO.md). The fixture is synthetic.
