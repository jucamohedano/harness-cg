# OpenEnv REPL demonstration review

This experiment applies a [seven-check rubric](RUBRIC.md) to previously graded
root trajectories. A model reading a response and making a grounded decision is
as valid as a Python operation on that response. Timing and fixed-code replay
are diagnostic evidence, not selection gates. The scripts do not run the
recorded programs, call a judge or train a model.

## Run

Python 3.11+; the reducer uses TracePress (tested with 0.3.1). Selection and
unit tests use only the standard library. From this directory:

```sh
python -m unittest discover -s . -p 'test_review.py'
# Set REVIEW and RUNS to private directories outside the checkout.
python reduce_turns.py --review-dir "$REVIEW" --runs-dir "$RUNS"
python summarize.py --review-dir "$REVIEW"
```

## Inputs

Keep traces, answers and review rationales private. Use a fresh review directory.
`receipts.json` is an array of records: `tag` identifies a batch, `idx` is
the zero-based draw ID, `run` names a directory under RUNS, `sha` is the
SHA-256 of the trace bytes, `question` and `context` are SHA-256 grouping
keys, `turns` is the root turn count, `exact` is the independently verified
single-answer verdict and `old` marks a previous nominee. Include `task` (task
ID) and `mode` (strategy). The episode ID is `tag:idx`.

For each run, the reducer expects `ops/verified/rlm-NNN.json` (zero-padded ID),
`ops/review/audit.json` and `ops/review/turns.json`. `audit_dir` can replace
`review`; `override_file` can specify a list of supplementary audit rows.
Both are relative to that run's `ops/`. These are inputs from an existing
trajectory audit, not a generic OpenEnv server log.

`reviews.json` contains exactly one assessment per correct receipt. Inspect
turns in order and cite where the observation informed a decision. For example:

```json
[{"tag":"demo","idx":0,"scores":"YYYYYYY","channel":"model","role":"solve",
  "turns":[2,3],"reason":"The reader identified a defuse. The root compared the remaining rounds and chose the only matching event."}]
```

Use the rubric order, with `Y` yes, `N` no, `?` unresolved, `-` not applicable
(only check 2 for a local episode). `channel`: `model`, `python`, `mixed`,
`none` or `unclear`. `role`: `solve`, `verify`, `repair`, `local` or `unclear`.
Optional `adjudications.json` maps episode IDs to complete replacement reviews.

## Outputs

`tracepress.json` stores per-episode facts. If you have those facts already,
skip the reducer. `decisions.json` includes all attempts; `selection.json`
and `local-controls.json` contain the selected delegation and local candidates.
`summary.json` reports counts. Incorrect attempts skip semantic review (`N......`).

Choose one passing example per (question, context), preferring delegation over
a local control, then a passing prior nominee, fewer errors, fewer unread calls,
fewer generated tokens and finally episode ID. Never split the same context
across train and evaluation. Selection does not certify training-format compatibility.
