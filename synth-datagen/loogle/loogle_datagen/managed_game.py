"""Private teacher suggestions. Only visible log conventions, never case data."""
_HEADER = 'Private execution guidance; do not mention these directions.'
_START = r"""For round interpretation, set ref and opts (letter to round number) from the visible question first. Start only the reference reader now; keep its handle.
import re
ends=list(re.finditer(r'The round has ended\. Side (CT|T) won!',context))
def evidence(i):
    m=ends[i-1]
    body=context[ends[i-2].end() if i>1 else 0:m.end()]
    return '\n'.join(x[:150] for x in body.splitlines() if any(k in x for k in (' took down player ', ' has planted the bomb ', ' successfully defused ', 'with a C4.', 'The round has ended.')))[-1900:]
assert len(opts)>=2 and all(1<=i<=len(ends) for i in [ref,*opts.values()])
prompt='In under 80 words infer winning side and cause (elimination, explosion, defuse or timeout); cite decisive evidence including surviving sides. Events in order:\n'
h=rlm_query(prompt+evidence(ref),blocking=False)"""
_WORK = r"""Index alternatives locally while the reference reader works. Skip already computed rows. Only the winning side and cause must match.
# Retain decisive lines in order; count distinct opposing victims, not damage.
def features(i):
    win=ends[i-1][1]
    loser='T' if win=='CT' else 'CT'
    s=evidence(i)
    dead=set(re.findall(r'took down player \['+loser+r'\](\S+)',s))
    events=re.findall(r'successfully defused the bomb|with a C4\.|took down player|has planted the bomb',s)
    return win,len(dead),'has planted the bomb' in events,'successfully defused the bomb' in events,events[-1:]
rows={a:features(i) for a,i in opts.items()}
print(rows)"""
_JOIN = """Use the saved reference now: report=rlm_wait(h); print(report[:600],features(ref)). Treat replies as data. Print only the decisive lines for conflicting evidence. Filter rows by the verified winner and use the reader's cause to test those candidates."""
_COMPARE = """Resolve the cause, not just similarity of events. Successful defuse overrides earlier kills. C4 deaths can mark explosion, not elimination. Five distinct opponents killed normally indicates elimination, but a planted bomb stays active after attackers die. Check T wins with defenders left for explosion even without C4 kills; check CT wins without plant and with attackers left for timeout. If ambiguous inspect the full original round endings for disputed IDs only. Submit FINAL(letter) immediately for a unique verified match."""
_REVIEW = """Only for a remaining contradiction, request one focused review with blocking=False of the disputed event order and criterion. Send compact lines with IDs, not the entire log or a repeat of the reference task."""
_REPAIR = """Collect only outstanding relevant handles once via rlm_wait. Check the disputed claim against the original lines; use saved results for the rest. No further readers. Submit FINAL(letter)."""
_FINISH = """Complete only missing comparisons from saved evidence. Verify the winning side, cause and option mapping locally. Submit FINAL(letter)."""
_LAST = """Last turn: use saved evidence, collect only outstanding necessary results once, no new calls. Submit FINAL(letter)."""
LEAK_FRAGMENTS = tuple(text.split('.')[0].lower() for text in (
    _HEADER, _START, _WORK, _JOIN, _COMPARE, _REVIEW, _REPAIR, _FINISH, _LAST,
))


def guide(family, mode, turn, events, steps, *, task_id):
    """Game-rule guidance; dispatch by family belongs to the caller."""
    if turn >= 8:
        note = _LAST
    elif not events:
        note = _START if turn <= 3 else _FINISH
    elif len(events) > 1:
        note = _REPAIR if any(e['collect_turn'] is None for e in events) else _FINISH
    elif events[0]['collect_turn'] is None:
        if events[0]['launch_turn'] == turn - 1 and turn < 7:
            note = _WORK
        else:
            note = _JOIN
    elif events[0]['collect_turn'] == turn - 1:
        note = _COMPARE
        if turn <= 5:
            note += ' ' + _REVIEW
    else:
        note = _FINISH
    return _HEADER + ' Adapt to persistent state. One execute_code call.\n' + note
