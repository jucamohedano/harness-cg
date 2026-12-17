"""Reduce verified turns locally with TracePress, without executing trace content."""

import argparse
import hashlib
import json
import os
from pathlib import Path

FIELDS = ("launch", "read", "chars", "tokens", "errors", "overlap")


def relative(root, name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a relative path under {root}")
    return root / path


def verified_json(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return json.loads(data)


def load_audit(directory, override):
    turns = json.loads((directory / "turns.json").read_bytes())
    audit = verified_json(directory / "audit.json", turns["audit_sha"])
    rows = {row["idx"]: row for row in audit["rows"]}
    if override is not None:
        patches = json.loads(override.read_bytes())
        if not isinstance(patches, list):
            raise ValueError(f"Expected a list of replacement audit rows: {override}")
        rows.update({row["idx"]: row for row in patches})
    return rows


def add_episode(tp, trials, key, trace, audit):
    launches = []
    reads = []
    errors = []
    overlap = []
    steps = trace["steps"]
    events = trace["events"]
    for step in steps:
        turn = step["turn"]
        launch_count = sum(e["launch_turn"] == turn for e in events)
        read_count = sum(e["collect_turn"] == turn for e in events)
        error = "Traceback (most recent call last)" in step.get("obs", "")
        overlaps = any(
            reader["start"] is not None
            and max(step["start"], reader["start"]) < min(step["end"], reader["end"])
            for reader in trace["reader"]
        )
        if launch_count:
            launches.append(turn)
        if read_count:
            reads.append(turn)
        if error:
            errors.append(turn)
        if overlaps:
            overlap.append(turn)
        trials.append(
            tp.Row(
                (("episode", key), ("turn", turn)),
                dict(
                    launch=launch_count,
                    read=read_count,
                    chars=len(step.get("obs", "")),
                    tokens=len(step["ids"]),
                    errors=int(error),
                    overlap=int(overlaps),
                ),
            )
        )
    return dict(
        launch_turns=launches,
        read_turns=reads,
        error_turns=errors,
        overlap_turns=overlap,
        expected=len(events),
        n=len(steps),
        unread=sum(e["collect_turn"] is None for e in events),
        async_count=sum(e["mode"] == "nonblocking" for e in events),
        same_turn=sum(
            e["mode"] == "nonblocking" and e["collect_turn"] == e["launch_turn"]
            for e in events
        ),
        child_effect=bool(audit.get("child_effect", False)),
        prior_replay=audit.get("replay", "not_run"),
        prior_flags=audit.get("rejected", []),
    )


def sum_turns(rows):
    return {field: sum(getattr(row, field) for row in rows) for field in FIELDS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--review-dir",
        type=Path,
        required=True,
        help="Read receipts.json and write tracepress.json here",
    )
    parser.add_argument(
        "--runs-dir", type=Path, required=True, help="Parent of run directories"
    )
    args = parser.parse_args()
    os.environ.update(
        TRACEPRESS_TELEMETRY="0",
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        HF_HUB_OFFLINE="1",
    )
    import tracepress as tp

    receipts = json.loads((args.review_dir / "receipts.json").read_bytes())
    trials = []
    facts = {}
    audits = {}
    for receipt in receipts:
        idx = receipt["idx"]
        key = f"{receipt['tag']}:{idx}"
        if key in facts:
            raise ValueError(f"Duplicate episode: {key}")
        ops = relative(args.runs_dir, receipt["run"]) / "ops"
        trace = verified_json(ops / f"verified/rlm-{idx:03}.json", receipt["sha"])
        directory = relative(ops, receipt.get("audit_dir", "review"))
        override = (
            relative(ops, receipt["override_file"])
            if receipt.get("override_file")
            else None
        )
        source = (directory, override)
        if source not in audits:
            audits[source] = load_audit(directory, override)
        audit = audits[source][idx]
        if audit["strict"] != receipt["exact"] or audit["sha"] != receipt["sha"]:
            raise ValueError(f"Audit disagrees with receipt: {key}")
        facts[key] = add_episode(tp, trials, key, trace, audit)

    out = (
        tp.from_rows(trials)
        .group_by("episode")
        .reduce(sum_turns, columns=dict.fromkeys(FIELDS, int))
        .collect()
    )
    stats = tp.last_run()
    if stats.calls != 0 or stats.errors != 0 or stats.status != "completed":
        raise RuntimeError(
            "Expected a completed TracePress run without model calls or errors"
        )
    if len(out) != len(receipts) or {row.episode for row in out} != facts.keys():
        raise ValueError("Reduced episodes do not match receipts")
    for row in out:
        episode = facts[row.episode]
        if not row.launch == episode["expected"] == row.read + episode[
            "unread"
        ] or row.errors != len(episode["error_turns"]):
            raise ValueError(f"Inconsistent totals: {row.episode}")
        episode.update({field: getattr(row, field) for field in FIELDS})
    result = dict(
        turns=len(trials), calls=stats.calls, errors=stats.errors, facts=facts
    )
    (args.review_dir / "tracepress.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print("verified", len(out), len(trials), stats.calls)


if __name__ == "__main__":
    main()
