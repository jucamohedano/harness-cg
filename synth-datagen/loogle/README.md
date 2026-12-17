# LooGLE-v2

**Real task.** Answer questions over very long real documents: financial filings, code repositories, game logs and
software version histories.

**Synthetic task** (`loogle-strategy-synth`). The same four domains, generated: fictional 10-K filings, Python
repositories with call graphs, game logs and version trees, with LooGLE-v2's question types, answer formats and
scoring. Sub-calls go to the same model (thinking off).

**Notes.**
- `notes/compact_v6_{finance,code,game,versions}_program.txt`: one compact program per domain (readers extract
  facts, Python aggregates, submit as soon as the result is computed).
- `notes/evidence_repair_reader_first_v1.txt`: a reader-first variant (the `reader-first` rows).

```bash
L=synth-datagen/loogle; O=outputs/synth-datagen/loogle   # needs PRIME_API_KEY (judge)
python $L/generate_batch.py --config $L/recipes/expand_batch.json --out $O/compact
python $L/generate_batch.py --config $L/recipes/reader_first_batch.json --out $O/reader_first
```
Each batch runs `synthetic_strategy_lab.py` per job, has a judge review the candidates (`review_candidates.py`:
delegation, efficiency, groundedness) and bundles the kept ones into `<out>/sft_sampled/train.jsonl`.

## Reviewing a private OpenEnv trace archive

Use the **archive** split, not the previously selected candidates. Download the pinned
`archive/attempts.parquet` with `hf download` and verify its `SHA256SUMS` outside
this checkout. Work in a new private directory. The adapter needs PyArrow; the
live reviewer uses the same judge client and credentials as the normal LooGLE run.

```bash
# From synth-datagen/loogle; ARCHIVE is a local parquet file, RUN must not exist.
umask 077
python prepare_openenv.py "$ARCHIVE" "$RUN"
python review_candidates.py "$RUN" --dry-run
```

The adapter checks recorded correctness, not prior reviewer decisions. Dry run
applies the turn and observation limits without contacting a judge. The defaults
are 6 turns and 8,000 observation characters. To compare all previously correct
traces, explicitly raise these limits as appropriate. Do not mix budget settings
when comparing results.

Only after permission to share the transcript, calls and scheduling metadata with
the configured endpoint and incur its cost:

```bash
python review_candidates.py "$RUN" --allow-openenv-judge --judge-model "$MODEL"
```

`OPENENV_RUBRIC` replaces the standard prompt for these runs only. The judge
must describe contribution, downstream use, factual checks and unnecessary work,
then justify its verdict with pre-indexed evidence IDs. Each root action has
an ID such as `T1-A1`; nonempty observations have IDs such as `T1-O1`.
The reviewer validates IDs locally and constrains supported structured responses
to the episode's IDs. Model-mediated or mixed use requires a cited observation
at or after collection and a later action. Python may consume results in the
same action. A valid reference proves location and order, not semantic agreement.
The reviewer includes deterministic diagnostics; an optional `independent_checks`
object in each trace can supply independently verified, non-sensitive factual
checks. Do not include prior verdicts or private answer keys. These checks are
sent to the selected endpoint and included in the cache signature. The direct
GPT-5.4-mini path uses medium reasoning effort and `store=false`. Both supported
model interpretation and programmatic use count. The judge cites root turns and
classifies reader use. `quality_passes` applies the gates; no frozen-code change
or timing overlap is required. Existing review caching and `--retry-errors` apply.
Use `quality_reviews.json` for per-attempt verdicts. The two exports
`sft_reviewed.jsonl` and `local_controls.jsonl` keep at most one accepted attempt
per question/context, preferring delegation, then fewer turns, less observation
text and earlier archive position. These are review records, not student-ready
token packs. Keep them private and validate tool replay and loss masks before SFT.
