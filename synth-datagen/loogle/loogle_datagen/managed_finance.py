"""Generation-only suggestions, not part of the task, API or student history."""

import runpy
from functools import lru_cache
from pathlib import Path

_HEADER = "Private execution guidance; do not mention these directions."
_INDEX = r"""First ground the record format in a compact observation. Adapt this Python sketch:
import re, json
files = re.split(r'(?m)^<FILE:[^>]+>',context)[1:]
print(len(files), files[0][-640:])"""
_BUILD = r"""Use a separate non-blocking text reader per condition. Copy the actual criterion verbatim from the question for that reader alone. Keep original zero-based file IDs. Define the helper in Python:
def request(letter, criterion, ids):
    lines={i:re.search(r'(?m)^Disclosure '+letter+r': (.+)$',files[i])[1] for i in ids}
    return criterion+'\nDecide for each company independently. Return only a JSON object mapping every supplied ID to true or false.\n'+json.dumps(lines)
ids=list(range(len(files)))
ha=rlm_query(request('A',criterion_a,ids),blocking=False)"""
_EARLY = """Both reviews can start independently. In the SAME cell as A, also launch
hb=rlm_query(request('B',criterion_b,ids),blocking=False)
Save both handles. In the next cell read only A because it determines the base amount. Leave the adjustment reader uncollected until that amount is computed."""
_LATE = """The second review depends on the first. Only launch A now. Never send B disclosures until A identifies eligible IDs; never supply unrelated issuers to either review. Keep handles in Python."""
_FIRST = r"""Read A once. Parse responses as data, never execute them. Check coverage and exact booleans. For instance:
def parse(raw, keys):
    d=json.loads(raw[raw.index('{'):raw.rindex('}')+1])
    assert set(d)=={str(i) for i in keys} and all(type(v) is bool for v in d.values())
    return {i:d[str(i)] for i in keys}
a=parse(rlm_wait(ha),ids)
selected=[i for i in ids if a[i]]"""
_STAGE = """Now use the actual first result to launch the second review over just that subset, without renumbering. Use the user's exact condition B:
hb=rlm_query(request('B',criterion_b,selected),blocking=False)
Then in your next cell compute the base from the saved selection before collecting B."""
_MATH = r"""Compute useful amounts for eligible issuers before reading the second response. Store the subtotal and adjustment dictionary for reuse. Do not collect B in this cell if still computing them.
rows={i:{k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',files[i].split('Schedule (USD thousands):')[-1])} for i in selected}
base=sum(r['total_liabilities']-r['current_liabilities'] for r in rows.values())
extra={i:r['total_assets']-r['current_assets'] for i,r in rows.items()}
print(len(extra),base)"""
_FINISH = """Collect B once and check that every requested ID has a Boolean. Use the previously saved results, not literal numbers. Example:
b=parse(rlm_wait(hb),KEYS)
result=base+sum(extra[i] for i in selected if b[i])
FINAL(result)"""
LEAK_FRAGMENTS = tuple(
    t.split(".")[0].casefold() for t in (_HEADER, _INDEX, _BUILD, _EARLY, _LATE, _FIRST, _STAGE, _MATH, _FINISH)
)


def _conditional(family, mode, turn, events, steps):
    if family != "finance" or mode not in ("selective", "staged") or not 1 <= turn <= 8:
        raise ValueError("unexpected profile")
    stage = mode == "staged"
    pending = [e for e in events if e["collect_turn"] is None]
    seen = [e["collect_turn"] for e in events if e["collect_turn"] is not None]
    ready = _FINISH.replace("KEYS", "selected" if stage else "ids")
    if turn == 1:
        note = _INDEX
    elif turn == 8:
        note = "No new calls. Collect remaining evidence and submit now."
    elif not events and turn <= 4:
        note = _BUILD + "\n" + (_LATE if stage else _EARLY)
    elif pending and not seen:
        note = _FIRST + "\n" + (_STAGE if stage else _MATH)
    elif stage and len(events) == 1 and seen:
        note = _STAGE
    elif stage and pending and seen and all(e["launch_turn"] == turn - 1 for e in pending):
        note = _MATH
    elif pending:
        note = ready
    else:
        note = "Finish from saved evidence. Repair only a specific observed gap. Submit the computed variable."
    return (
        f"{_HEADER} One concise execute_code call. Adapt to the actual persistent state. {8 - len(events)} reader calls left.\n"
        + note
    )


"""Private teacher-only finance program. No case data, answer keys or student prompts."""
A_HEADER = _HEADER
A_INDEX = r"""First locate the document boundaries and inspect a single compact filing tail so the data layout is grounded in your observations. Use e.g.
import re, json
files = re.split(r'(?m)^<FILE:[^>]+>', context)[1:]
print(len(files), files[0][-650:])
Plan an early division of labour: semantic eligibility to a reader, numerical operations to Python. Do not solve first and ask for confirmation."""
A_LAUNCH = r"""Delegate the actual decision on ambiguous prose before doing arithmetic. For each required criterion separately, gather its complete Disclosure line from EVERY filing. Do not send a guessed window or the balance sheet. Example pattern, adapt the letter and quote the exact test from the user:
lines = {i:re.search(r'(?m)^Disclosure A: (.+)$',f)[1] for i,f in enumerate(files)}
assert all(lines.values())
prompt = criterion + '\nDecide separately for each file at year-end. Return only a JSON object mapping every given file ID to true or false.\n' + json.dumps(lines)
h = rlm_query(prompt, blocking=False)
For two conditions launch both now with separate handles and the corresponding lines. Never request an irrelevant second opinion. Save handles, print a coverage count, and leave the independent numerical work for the next cell."""
A_WORK = r"""Process the numerical side for all issuers now, without collecting if there is independent work. Extract each Schedule with e.g.
rows = {i:dict((k,int(v)) for k,v in re.findall(r'(\w+)=(\d+)',f.split('Schedule (USD thousands):')[-1])) for i,f in enumerate(files)}
Use these rows to compute and store the requested per-issuer amounts as an integer-keyed dictionary. For ranking, also save exact ratios using fractions.Fraction. Check coverage and print counts, not raw tables. Do not rebuild these results later. If genuinely blocked, wait immediately instead."""
A_JOIN = r"""Collect each remaining handle once, parse the returned data directly and validate all IDs. E.g.
raw = rlm_wait(h)
flags = json.loads(raw[raw.index('{'):raw.rindex('}')+1])
assert set(flags)=={str(i) for i in range(len(files))} and all(type(v) is bool for v in flags.values())
Use the actual parsed booleans to filter your saved amounts. If two criteria apply, combine both by file ID. Rank only eligible issuers if asked. Use the requested units. Repair a missing field by checking its source, never by guessing. If complete, submit FINAL(result) now."""
A_FINISH = "Reuse the saved reader data and numerical results. Repair only a specific gap. Finish with FINAL(result), passing a computed variable, not a copied number."
ALEAK_FRAGMENTS = tuple(t.split(".")[0].casefold() for t in (A_HEADER, A_INDEX, A_LAUNCH, A_WORK, A_JOIN, A_FINISH))


def _complementary(family, mode, turn, events, steps):
    if (family, mode) != ("finance", "complementary") or not 1 <= turn <= 8:
        raise ValueError("unexpected profile")
    pending = [e for e in events if e["collect_turn"] is None]
    if turn == 1:
        note = A_INDEX
    elif turn == 8:
        note = (A_JOIN if pending else A_FINISH) + " No new calls. Submit on this turn."
    elif pending:
        fresh = all(e["launch_turn"] == turn - 1 for e in pending)
        note = A_WORK if fresh and turn < 7 and len(pending) == len(events) else A_JOIN
    elif not events and turn <= 4:
        note = A_LAUNCH
    else:
        note = A_FINISH
    return (
        f"{A_HEADER} One concise execute_code call. Turn {turn}/8. {8 - len(events)} calls left, max 4 in flight.\n"
        + note
    )


LEAK_FRAGMENTS = LEAK_FRAGMENTS + ALEAK_FRAGMENTS


def _original(family, mode, turn, events, steps, *, task_id):
    if mode != ("complementary", "selective", "staged")[task_id % 3]:
        raise ValueError("inconsistent mode")
    if mode == "complementary":
        return _complementary(family, mode, turn, events, steps)
    text = _conditional(family, mode, turn, events, steps)
    if task_id // 3 % 2:
        text = (
            text.replace("_liabilities", "_swapfield")
            .replace("_assets", "_liabilities")
            .replace("_swapfield", "_assets")
        )
    return text


# Replace only the reader interface of the prior generation note. No source-specific labels.
_SHARD = r"""Preserve the exact test from the question. Use the site it names to isolate a clause before delegating. Copy each required criterion line into ca or cb. Use the original zero-based filing IDs. Here is a compact helper pattern for this REPL:
import re,json
ids=list(range(len(files)))
def launch(letter,test,keys):
    snippets={}
    for i in keys:
        raw=re.search(r'(?m)^Disclosure '+letter+r': (.+)$',files[i])[1]
        hits=[p.strip() for p in raw.split(';') if p.split(':',1)[0].strip().lower() in test.lower().split()]
        snippets[i]=hits[0] if len(hits)==1 else raw
    batches=[]
    for j in range(0,len(keys),3):
        part={i:snippets[i] for i in keys[j:j+3]}
        p=test+'\nClassify each supplied company independently. Return only a JSON object mapping every original ID to true or false.\n'+json.dumps(part)
        batches.append((list(part),rlm_query(p,blocking=False)))
    return batches
def collect(batches):
    out={}
    for keys,h in batches:
        raw=rlm_wait(h)
        d=json.loads(raw[raw.index('{'):raw.rindex('}')+1])
        assert set(d)==set(map(str,keys)) and all(type(v) is bool for v in d.values())
        out.update({int(i):v for i,v in d.items()})
    return out
ha=launch('A',ca,ids)"""
_MERGE = "Merge every required group once, with a=collect(ha) and, if required, b=collect(hb). Keep integer IDs and apply the actual returned flags to the saved amounts. Submit FINAL(result) as a computed variable."
LEAK_FRAGMENTS = LEAK_FRAGMENTS + (_SHARD.split(".")[0].lower(),)


def guide(family, mode, turn, events, steps, *, task_id):
    original = _original(family, mode, turn, events, steps, task_id=task_id)
    if turn == 1:
        return original
    if turn == 8:
        return (
            _HEADER
            + " Last turn: finish from available evidence; collect remaining handles, no new calls. Submit computed answer."
        )
    if not events and turn <= 4:
        if mode == "staged":
            end = "Only A now. Prepare B after A selects the eligible companies."
        elif mode == "selective":
            end = "Also hb=launch('B',cb,ids) now. Read only A in the next cell; save B for the adjustment."
        else:
            end = "If the question also requests B, launch hb=launch('B',cb,ids) now too. Do the independent arithmetic next cell before reading."
        return _HEADER + "\n" + _SHARD + "\n" + end
    if mode == "complementary":
        return original.replace(A_JOIN, _MERGE)
    if mode == "staged" and "launch the second review" in original:
        return (
            _HEADER
            + "\nUse a=collect(ha); selected=[i for i in ids if a[i]]. Now start hb=launch('B',cb,selected) with only those IDs. If already collected, reuse a. Keep B for later; calculate the base next."
        )
    return (
        original.replace(
            _FIRST, "Collect only A with a=collect(ha); selected=[i for i in ids if a[i]]. Leave B for next cell."
        )
        .replace("b=parse(rlm_wait(hb),ids)", "b=collect(hb)")
        .replace("b=parse(rlm_wait(hb),selected)", "b=collect(hb)")
    )




@lru_cache(maxsize=1)
def _native_score():
    path = Path(__file__).resolve().parents[3] / "environments/synthetic/loogle_v2/loogle_v2_synth/scoring.py"
    return runpy.run_path(str(path))["score_answer"]


def score(prediction, gold_answer, answer_type, options):
    return _native_score()("" if prediction is None else str(prediction), str(gold_answer), answer_type, options)
