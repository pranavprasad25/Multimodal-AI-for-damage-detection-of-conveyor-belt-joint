"""Replay the same frozen inspection passes with each branch alone and together."""

import argparse
import hashlib
import json
import platform
import sys
from collections import defaultdict
from pathlib import Path

from scripts.bench_sensor_log import finite_number, text_field
from scripts.freeze_paired_splits import verify_frozen_split
from scripts.fuse_inspection import DEFAULT_MAX_AGE, HIGH_SCORE, REVIEW_CONFIDENCE
from scripts.inspection_replay import replay
from scripts.paired_scoring import ALERTS, references, score_run, summarize
from scripts.replay_sync import validate_replay_record

ARMS = {"sensor": ("sensor",), "vision": ("vision",), "fusion": ("sensor", "vision")}
RATES = ("recall", "false_per_healthy_hour", "false_per_operating_hour",
         "joint_overall", "joint_among_matches", "latency_coverage", "lead_coverage", "early_fraction")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def records_hash(records):
    return digest(json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def freeze(manifest, records):
    """Validate the scoring projection of the frozen holdout before running any arm."""
    if (manifest["schema_version"] != 1 or manifest["origin"] not in ("recorded", "synthetic")
            or not manifest["runs"]):
        raise ValueError("Expected a version 1 holdout manifest with runs.")
    text_field(manifest, "dataset_id")
    tolerance = manifest["tolerance_ms"]
    if not finite_number(tolerance) or tolerance < 0:
        raise ValueError("Invalid synchronization tolerance.")
    versions = manifest["checkpoints"]
    for name in ARMS["fusion"]:
        text_field(versions, name)
    indexed = {}
    for run in manifest["runs"]:
        rid = text_field(run, "run_id")
        if run["split"] != "holdout" or rid in indexed:
            raise ValueError("Expected unique holdout runs.")
        text_field(run, "group_id")
        text_field(run, "condition")
        ids, *_ = references(run)
        indexed[rid] = (set(ids), [])
    for raw in records:
        row = validate_replay_record(raw)
        rid = row["run_id"]
        if (rid not in indexed or row["pass_id"] not in indexed[rid][0]
                or any(row[k] != manifest[k] for k in ("origin", "dataset_id"))):
            raise ValueError("Input outside frozen run, origin, dataset or reference passes.")
        if (row["model_version"] != versions[row["modality"]]
                and not (row["model_version"] == "capture-only-v1" and row["quality"] != "valid")):
            raise ValueError("Model version differs from the frozen checkpoint.")
        indexed[rid][1].append(raw)
    for run in manifest["runs"]:
        if records_hash(indexed[run["run_id"]][1]) != run["records_sha256"]:
            raise ValueError(f"Records hash differs for {run['run_id']}.")
    return {rid: rows for rid, (_, rows) in indexed.items()}


def run_arm(run, records, arm, tolerance):
    enabled = ARMS[arm]
    selected = [r for r in records if r["modality"].strip() in enabled]
    result = replay(selected, tolerance_ms=tolerance)
    observed = {(r["pass_id"].strip(), r["modality"].strip()) for r in selected}
    by_pass = {e["pass_id"]: e for e in result["events"]}
    ordered = [by_pass[p["pass_id"]]["evaluated_at"] for p in run["passes"] if p["pass_id"] in by_pass]
    if ordered != sorted(ordered):
        raise ValueError("Replay chronology disagrees with the frozen pass order.")
    rows = []
    for ref in run["passes"]:
        pid = ref["pass_id"]
        event = by_pass.get(pid)
        timing = ref.get("timing", {}).get(arm, {})
        row = {
            "pass_id": pid, "at_s": ref["at_s"], "event": event,
            "status": event["status"] if event else "insufficient_data",
            "data_status": event["data_status"] if event else "unavailable",
            "joint_id": event["joint_id"] if event else None,
            "availability": {
                name: ("masked" if name not in enabled else
                       event[name]["availability"] if event else
                       "rejected" if (pid, name) in observed else "missing")
                for name in ARMS["fusion"]
            },
        }
        for key in ("emission_s", "scheduled_s", "delivered_s"):
            row[key] = timing.get(key)
        rows.append(row)
    scored = score_run(run, rows)
    scored["rejected"] = result["rejected"]
    scored["metrics"] = summarize([scored])
    return scored


def check_holdout(manifest, split):
    """Bind scoring to every held-out run in a verified T38 artifact."""
    if split is None:
        if manifest["origin"] == "recorded" or "split_sha256" in manifest:
            raise ValueError("Supply the T38 source manifest and frozen split for this comparison.")
        return
    if (manifest["origin"] != split["origin"]
            or manifest.get("split_sha256") != split["split_sha256"]
            or sorted(r["run_id"] for r in manifest["runs"]) != split["splits"]["holdout"]):
        raise ValueError("Scoring projection disagrees with the frozen T38 holdout.")
    by_id = {row["run_id"]: row for row in split["runs"]}
    for run in manifest["runs"]:
        source = by_id[run["run_id"]]
        if any(run.get(key) != source[key] for key in ("specimen_id", "session_id")):
            raise ValueError("Scoring specimen or session differs from T38.")
        if source.get("label_sha256") != run.get("label_sha256"):
            raise ValueError("Independent label digest differs from T38.")


def evaluate(manifest, records, *, verified_split=None):
    check_holdout(manifest, verified_split)
    indexed = freeze(manifest, records)
    runs = {}
    grouped = defaultdict(list)
    for run in manifest["runs"]:
        rid = run["run_id"]
        grouped[run["condition"]].append(rid)
        runs[rid] = {arm: run_arm(run, indexed[rid], arm, manifest["tolerance_ms"]) for arm in ARMS}

    def aggregate(ids):
        return {arm: summarize([runs[rid][arm] for rid in ids]) for arm in ARMS}

    pooled = aggregate(runs)
    differences = {}
    for baseline in ("sensor", "vision"):
        differences[baseline] = {}
        for name in RATES:
            a, b = pooled["fusion"][name]["value"], pooled[baseline][name]["value"]
            differences[baseline][name] = a - b if a is not None and b is not None else None
    return {
        "schema_version": 1, "origin": manifest["origin"], "dataset_id": manifest["dataset_id"],
        "config": {"checkpoints": manifest["checkpoints"], "tolerance_ms": manifest["tolerance_ms"],
                   "split_sha256": manifest.get("split_sha256"),
                   "max_age_s": DEFAULT_MAX_AGE.total_seconds(), "high_score": HIGH_SCORE,
                   "review_confidence": REVIEW_CONFIDENCE, "alert_statuses": list(ALERTS),
                   "rearm": "next evaluated below threshold", "policy_version": 1},
        "runs": runs, "pooled": pooled, "fusion_minus_baseline": differences,
        "by_condition": {name: aggregate(ids) for name, ids in grouped.items()},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+", help="Capture replay JSON or branch record arrays")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, help="Full T38 manifest including train and dev")
    parser.add_argument("--frozen-split", type=Path, help="Previously frozen T38 report")
    args = parser.parse_args(argv)
    try:
        inputs = [args.manifest, *args.inputs]
        if bool(args.split_manifest) != bool(args.frozen_split):
            raise ValueError("Provide both --split-manifest and --frozen-split.")
        split_paths = [args.split_manifest, args.frozen_split] if args.split_manifest else []
        if args.output.resolve() in {path.resolve() for path in inputs + split_paths}:
            raise ValueError("Output must not overwrite a frozen input.")
        blobs = [path.read_bytes() for path in inputs]
        manifest = json.loads(blobs[0].decode("utf-8-sig"))
        records, rejected = [], []
        for blob in blobs[1:]:
            data = json.loads(blob.decode("utf-8-sig"))
            if isinstance(data, dict):
                rejected.extend(data.get("rejected", []))
                data = data["records"]
            if not isinstance(data, list):
                raise ValueError("Expected a saved replay or array of branch records.")
            records.extend(data)
        split = None
        if split_paths:
            split_blobs = [p.read_bytes() for p in split_paths]
            full, split = [json.loads(b.decode("utf-8-sig")) for b in split_blobs]
            verify_frozen_split(full, split, args.split_manifest.parent)
            inputs.extend(split_paths)
            blobs.extend(split_blobs)
        report = evaluate(manifest, records, verified_split=split)
        report["capture_rejections"] = rejected
        report["provenance"] = {
            "command": ["python", "-m", "scripts.evaluate_paired", *(sys.argv[1:] if argv is None else argv)],
            "python": platform.python_version(), "platform": platform.platform(),
            "inputs": [{"path": str(p), "sha256": digest(b)} for p, b in zip(inputs, blobs)],
            "code_sha256": {name: digest(Path(__file__).with_name(name).read_bytes()) for name in (
                "evaluate_paired.py", "paired_scoring.py", "inspection_replay.py", "freeze_paired_splits.py",
                "replay_sync.py", "fuse_inspection.py", "inspection_evidence.py", "bench_sensor_log.py")},
        }
        payload = json.dumps(report, indent=2, allow_nan=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
        print(f"Saved {report['origin']} comparison for {len(report['runs'])} run(s) to {args.output}")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        parser.exit(1, f"Paired evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
