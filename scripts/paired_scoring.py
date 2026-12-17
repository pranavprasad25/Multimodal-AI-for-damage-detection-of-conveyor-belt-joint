"""Score frozen reference passes and episode starts on a shared run clock."""

from collections import Counter
from statistics import median

from scripts.bench_sensor_log import finite_number, text_field
from scripts.fuse_inspection import INSPECTION_LEVEL

ALERTS = ("inspect", "priority_inspection")


def interval(pair):
    if (not isinstance(pair, list) or len(pair) != 2
            or not all(map(finite_number, pair)) or pair[0] >= pair[1]):
        raise ValueError("Expected a finite, increasing [start, end) interval.")
    return tuple(pair)


def union(pairs):
    merged = []
    for start, end in sorted(map(interval, pairs)):
        if merged and start <= merged[-1][1]:
            start = merged[-1][0]
            end = max(end, merged.pop()[1])
        merged.append((start, end))
    return merged


def subtract(periods, exclusions):
    for lo, hi in exclusions:
        periods = [(a, b) for start, end in periods
                   for a, b in ((start, min(lo, end)), (max(hi, start), end)) if a < b]
    return periods


def duration(periods):
    return sum(b - a for a, b in periods)


def contains(periods, t):
    return any(a <= t < b for a, b in periods)


def references(run):
    passes = [text_field(p, "pass_id") for p in run["passes"]]
    times = [p["at_s"] for p in run["passes"]]
    if (len(set(passes)) != len(passes) or not all(map(finite_number, times))
            or times != sorted(times)):
        raise ValueError("Reference passes must be unique and in time order.")
    at = dict(zip(passes, times))
    operating = union(run["operating"])
    exclusions = union(run.get("excluded", []))
    scorable = subtract(operating, exclusions)
    healthy = subtract(union(run["healthy"]), exclusions)
    if subtract(healthy, scorable):
        raise ValueError("Healthy time must be within operating time.")
    eligible, excluded, seen = [], [], set()
    for event in run["events"]:
        key = text_field(event, "event_id")
        ids = event["pass_ids"]
        if key in seen or not isinstance(ids, list) or not ids or not set(ids) <= set(passes):
            raise ValueError("Duplicate target or unknown eligible pass.")
        seen.add(key)
        if event.get("joint_id") is not None:
            text_field(event, "joint_id")
        if event.get("endpoint_s") is not None:
            text_field(event, "endpoint")
            if not finite_number(event["endpoint_s"]):
                raise ValueError("Invalid endpoint time.")
        lo, hi = interval(event["window"])
        if any(not lo <= at[pid] < hi for pid in ids):
            raise ValueError("Eligible reference pass outside its event window.")
        if not any(a <= lo and hi <= b for a, b in scorable):
            excluded.append({"event_id": key, "reason": "window_not_fully_scorable"})
            continue
        for other in eligible:
            a, b = other["window"]
            if set(ids).intersection(other["pass_ids"]) and max(a, lo) < min(b, hi):
                raise ValueError("Ambiguous event windows for the same pass.")
        eligible.append(event)
    return passes, eligible, excluded, scorable, healthy, duration(operating) - duration(scorable)


def score_run(run, rows):
    """Apply the protocol to a complete, pass-ordered trace for one arm."""
    passes, events, excluded, operating, healthy, lost = references(run)
    if [row["pass_id"] for row in rows] != passes:
        raise ValueError("Trace must include every frozen pass in reference order.")
    active = False
    starts = []
    counts = Counter(operating_s=duration(operating), healthy_s=duration(healthy), excluded_s=lost,
                     eligible=len(events), known=sum(e.get("joint_id") is not None for e in events),
                     endpoints=sum(e.get("endpoint_s") is not None for e in events),
                     excluded_events=len(excluded), passes=len(rows))
    trace = []
    for ref, row in zip(run["passes"], rows):
        status = row["status"]
        counts["data_" + row["data_status"]] += 1
        for branch, availability in row["availability"].items():
            counts[f"{branch}_{availability}"] += 1
        if status == "insufficient_data":
            transition = "abstain"
        elif status not in INSPECTION_LEVEL:
            raise ValueError("Unknown inspection status.")
        elif status in ALERTS:
            transition = "repeat" if active else "start"
            if not active:
                if not finite_number(row.get("emission_s")):
                    raise ValueError("An alert start requires an emission on the run clock.")
                if row["emission_s"] < ref["at_s"]:
                    raise ValueError("Alert emission precedes the reference pass.")
                starts.append(row)
            active = True
        else:
            transition = "rearm" if active else "below"
            active = False
        counts[transition] += 1
        trace.append(dict(row, transition=transition))

    matched, unmatched, latencies, leads = {}, [], [], []
    for row in sorted(starts, key=lambda r: (r["emission_s"], r["pass_id"])):
        t, pid = row["emission_s"], row["pass_id"]
        target = next((e for e in events if pid in e["pass_ids"] and contains([e["window"]], t)), None)
        if not contains(operating, t):
            reason = "outside_scorable_time"
            counts["outside"] += 1
        elif target is None or target["event_id"] in matched:
            reason = "duplicate" if target else "no_eligible_window"
            counts["false"] += 1
            counts["false_healthy"] += int(contains(healthy, t))
        else:
            key = target["event_id"]
            known = target.get("joint_id") is not None
            correct = known and row.get("joint_id") == target["joint_id"]
            counts["matched"] += 1
            counts["matched_known"] += int(known)
            counts["correct"] += int(correct)
            scheduled, delivered = row.get("scheduled_s"), row.get("delivered_s")
            latency = lead = None
            if finite_number(scheduled) and finite_number(delivered) and delivered >= scheduled:
                latency = delivered - scheduled
                latencies.append(latency)
            if target.get("endpoint_s") is not None:
                counts["matched_endpoint"] += 1
                mapping = run.get("clock_mapping") or {}
                if mapping.get("verified") is True:
                    text_field(mapping, "source")
                    lead = target["endpoint_s"] - t
                    leads.append(lead)
                    counts["early"] += int(lead > 0)
            matched[key] = dict(pass_id=pid, joint_correct=correct if known else None,
                                latency_s=latency, lead_s=lead)
            continue
        unmatched.append(dict(pass_id=pid, emission_s=t, reason=reason))
    counts["missed"] = len(events) - len(matched)
    counts["endpoint_misses"] = counts["endpoints"] - counts["matched_endpoint"]
    counts["latency_unavailable"] = len(matched) - len(latencies)
    counts["lead_unavailable"] = counts["matched_endpoint"] - len(leads)
    return dict(counts=dict(counts), latencies=latencies, leads=leads, trace=trace,
                matched=matched, unmatched=unmatched, excluded=excluded,
                missed=[e["event_id"] for e in events if e["event_id"] not in matched])


def summarize(results):
    counts = Counter()
    latencies, leads = [], []
    for result in results:
        counts.update(result["counts"])
        latencies.extend(result["latencies"])
        leads.extend(result["leads"])

    def rate(numerator, denominator):
        return {"numerator": numerator, "denominator": denominator,
                "value": numerator / denominator if denominator else None}

    return {
        "counts": dict(counts),
        "recall": rate(counts["matched"], counts["eligible"]),
        "false_per_healthy_hour": rate(counts["false_healthy"], counts["healthy_s"] / 3600),
        "false_per_operating_hour": rate(counts["false"], counts["operating_s"] / 3600),
        "joint_overall": rate(counts["correct"], counts["known"]),
        "joint_among_matches": rate(counts["correct"], counts["matched_known"]),
        "latency_median_s": median(latencies) if latencies else None,
        "latency_coverage": rate(len(latencies), counts["eligible"]),
        "lead_median_s": median(leads) if leads else None,
        "lead_coverage": rate(len(leads), counts["endpoints"]),
        "early_fraction": rate(counts["early"], counts["endpoints"]),
    }
