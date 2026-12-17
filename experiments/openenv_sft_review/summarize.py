"""Apply reviewed SFT rubric labels; do not generate or infer semantic judgments."""

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path


def identity(record):
    return f"{record['tag']}:{record['idx']}"


def validate(review, receipt, facts):
    key = identity(receipt)
    scores = review["scores"]
    local = facts["launch"] == 0
    if not re.fullmatch(r"[YN?][YN?-][YN?]{5}", scores) or (scores[1] == "-") != local:
        raise ValueError(f"{key}: invalid rubric scores or delegation applicability")
    if review["channel"] not in ("python", "model", "mixed", "none", "unclear"):
        raise ValueError(f"{key}: invalid channel")
    if review["role"] not in ("solve", "verify", "repair", "local", "unclear"):
        raise ValueError(f"{key}: invalid role")
    if not review["reason"].strip() or not all(
        type(t) is int and 1 <= t <= receipt["turns"] for t in review["turns"]
    ):
        raise ValueError(f"{key}: invalid rationale or evidence turns")
    if "N" in scores:
        return "reject"
    if "?" in scores:
        return "hold"
    if local:
        return "control"
    if (
        not facts["read"]
        or review["channel"] in ("none", "unclear")
        or review["role"] in ("local", "unclear")
    ):
        raise ValueError(f"{key}: delegation pass requires a read, channel and role")
    return "pass"


def evaluate(receipts, facts, reviews, adjudications=None):
    """Return one decision per receipt and select at most one candidate per question/context."""
    adjudications = adjudications or {}
    ids = {identity(r) for r in receipts}
    if len(ids) != len(receipts) or ids != set(facts):
        raise ValueError("Duplicate receipt or unmatched turn metrics")
    expected = {identity(r) for r in receipts if r["exact"]}
    by_id = {identity(r): r for r in reviews}
    if len(by_id) != len(reviews) or set(by_id) != expected:
        raise ValueError("Expected exactly one review per correct receipt")
    for key, replacement in adjudications.items():
        if key not in by_id or identity(replacement) != key:
            raise ValueError(f"Unmatched adjudication: {key}")
        by_id[key] = replacement

    rows = []
    passing = defaultdict(list)
    for r in receipts:
        key = identity(r)
        fact = facts[key]
        if r["exact"]:
            x = by_id[key]
            decision = validate(x, r, fact)
        else:
            decision = "reject"
            x = dict(
                scores="N......",
                channel="unscored",
                role="unscored",
                turns=[],
                reason="Failed independent answer check. Other checks not scored.",
            )
        row = dict(
            id=key,
            **r,
            **fact,
            scores=x["scores"],
            decision=decision,
            channel=x["channel"],
            role=x["role"],
            evidence_turns=x["turns"],
            reason=x["reason"],
            selected=False,
        )
        rows.append(row)
        if decision in ("pass", "control"):
            passing[r["question"], r["context"]].append(row)
    for options in passing.values():
        best = min(
            options,
            key=lambda x: (
                x["decision"] != "pass",
                not x["old"],
                x["errors"],
                x["unread"],
                x["tokens"],
                x["id"],
            ),
        )
        best["selected"] = True
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", required=True, type=Path)
    args = parser.parse_args()
    root = args.review_dir
    os.umask(0o077)
    overrides = root / "adjudications.json"
    rows = evaluate(
        json.loads((root / "receipts.json").read_bytes()),
        json.loads((root / "tracepress.json").read_bytes())["facts"],
        json.loads((root / "reviews.json").read_bytes()),
        json.loads(overrides.read_bytes()) if overrides.exists() else None,
    )
    selected = [r for r in rows if r["selected"] and r["decision"] == "pass"]
    controls = [r for r in rows if r["selected"] and r["decision"] == "control"]
    summary = dict(
        outcomes=Counter(r["decision"] for r in rows),
        selected=len(selected),
        controls=len(controls),
        channels=Counter(r["channel"] for r in selected),
        turns=sum(r["turns"] for r in selected),
    )
    for name, data in [
        ("decisions", rows),
        ("selection", selected),
        ("local-controls", controls),
        ("summary", summary),
    ]:
        (root / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
