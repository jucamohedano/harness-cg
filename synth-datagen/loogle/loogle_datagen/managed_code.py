"""Teacher-only call graph hints adapted from notes/compact_v6_code_program.txt."""

_HEADER = 'Private execution guidance; do not mention these directions.'
_START = r"""Delegate just question extraction now. Copy the actual question and four options verbatim into TASK; save the handle without waiting.
TASK = 'REPLACE WITH QUESTION AND OPTIONS'
h = rlm_query('Extract only JSON: {"K":integer node depth threshold,"opts":[[letter,caller,callee],...]}. Preserve path.py::Class.method IDs exactly. For cannot, repeat the shared target as callee. Include all four. No solution or prose.\n'+TASK,blocking=False)"""

_WORK = r"""Build the independent call graph before collecting the reader. Never execute source. Adapt this for absolute imports and typed receivers:
import ast,re
parts=re.split(r'(?m)^<File>: *([^\n]+)\n',context)
files={p.strip():s for p,s in zip(parts[1::2],parts[2::2]) if p.strip().endswith('.py')}
mods={}
for p in files:
    bits=p[:-3].split('/')
    for i in range(len(bits)):
        mods.setdefault('.'.join(bits[i:]),p+'::')
D,I,bad={},{},[]
func=(ast.FunctionDef,ast.AsyncFunctionDef)
for p,s in files.items():
    try: tree=ast.parse(s)
    except SyntaxError:
        bad.append(p); continue
    pre=p+'::'
    im=I[pre]={}
    for n in tree.body:
        if isinstance(n,ast.ImportFrom) and n.module in mods:
            for a in n.names: im[a.asname or a.name]=mods[n.module]+a.name
        if isinstance(n,ast.Import):
            for a in n.names:
                if a.name in mods: im[a.asname or a.name]=mods[a.name]
        if isinstance(n,func): D[pre+n.name]=(pre,'',n)
        if isinstance(n,ast.ClassDef):
            c=pre+n.name
            for m in n.body:
                if isinstance(m,func): D[c+'.'+m.name]=(pre,c,m)

def target(x):
    if isinstance(x,ast.Name): return local.get(x.id,pre+x.id)
    if isinstance(x,ast.Call): return target(x.func)
    if isinstance(x,ast.Attribute):
        base=target(x.value)
        return base+('' if base.endswith('::') else '.')+x.attr
    return ''
byname={}
for name,(_,_,node) in D.items(): byname.setdefault(node.name,[]).append(name)
E={}
for q,(pre,c,n) in D.items():
    local=dict(I[pre],self=c,cls=c)
    E[q]=set()
    for x in ast.walk(n):
        if isinstance(x,ast.Assign) and isinstance(x.value,ast.Call):
            for t in x.targets:
                if isinstance(t,ast.Name): local[t.id]=target(x.value.func)
        if isinstance(x,ast.Call):
            v=target(x.func)
            if v+'.__init__' in D: v+='.__init__'
            if v not in D and isinstance(x.func,ast.Attribute):
                name=x.func.attr
                if c and c+'.'+name in D: v=c+'.'+name
                elif len(byname.get(name,[]))==1: v=byname[name][0]
            if v in D: E[q].add(v)
print(len(files),len(D),sum(map(len,E.values())),bad[:3])"""

_JOIN = r"""Collect once and verify K and exact IDs against TASK. Use returned fields; repair malformed or mismatched fields locally. Count nodes, preserving cycles by layer.
import json
raw=rlm_wait(h)
Q=json.loads(raw[raw.find('{'):raw.rfind('}')+1])
K,opts=int(Q['K']),Q['opts']
print(K,opts)
assert len(opts)==4 and {l for l,a,b in opts}==set('ABCD')
assert all(a in D and b in D for l,a,b in opts)
"""
_DEPTH = """def depths(a,b):
    frontier={a}
    hits=[]
    for d in range(1,K+3):
        if b in frontier: hits.append(d)
        frontier={v for u in frontier for v in E[u]}
    return hits
walks={l:depths(a,b) for l,a,b in opts}
strict=[l for l,w in walks.items() if w and min(w)==K+1]
print(walks,strict)"""
_COMPARE = """Check all four depth lists. If one first reaches at K+1 and the rest reach within K, submit FINAL(strict[0]) now. Missing paths may mean missed edges. Inspect disputed calls/imports locally; only if ambiguous send one short excerpt with candidate bindings for targeted resolution via review=rlm_query(prompt,blocking=False)."""
_REPAIR = """Collect the saved review exactly once with rlm_wait(review). Verify bindings against source, correct affected edges and recompute. Submit FINAL(letter)."""
_FINISH = """Use saved evidence and fix only remaining errors locally. Check option IDs and threshold; prefer unique strict match, then unique K+1 walk. Submit FINAL(letter)."""
_LAST = 'Last turn: collect any pending handles once, no new calls. Submit FINAL(letter) from best available evidence.'
LEAK_FRAGMENTS = tuple(t.split('.')[0].lower() for t in (
    _HEADER, _START, _WORK, _JOIN, _COMPARE, _REPAIR, _FINISH, _LAST))


def guide(family, mode, turn, events, steps, *, task_id):
    pending = [e for e in events if e['collect_turn'] is None]
    if turn >= 8:
        note = _LAST
    elif not events:
        note = _START if turn <= 3 else _FINISH
    elif pending and len(events) == 1:
        if pending[0]['launch_turn'] == turn - 1 and turn < 7:
            note = _WORK
        else:
            note = _JOIN + _DEPTH
    elif pending:
        note = _REPAIR
    elif len(events) == 1 and events[0]['collect_turn'] == turn - 1 and turn <= 6:
        note = _COMPARE
    else:
        note = _FINISH
    return _HEADER + ' Adapt to persistent state. One execute_code call.\n' + note
