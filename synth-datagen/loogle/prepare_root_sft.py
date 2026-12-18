"""Offline Qwen3.5-9B loss-on-last-action windows from the reviewed inventory."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
import transformers
from generate_managed import TOOLS, action
from prepare_openenv import verified
from transformers import AutoTokenizer

STOP = 248046


def windows(t, tok):
    history = [dict(role='system', content=t['system']), dict(role='user', content=t['question'])]
    for i, step in enumerate(t['steps'], 1):
        text = step['text']
        parsed = action(text)
        if not parsed or parsed[1] != step['code'] or not step['stop'] or i != step['turn']:
            raise ValueError('action')
        prose, code = parsed
        history.append(dict(role='user', content=f'Turn {i}/8:'))
        prefix = tok.apply_chat_template(history, tools=TOOLS, enable_thinking=False,
                                         tokenize=True, return_dict=False, add_generation_prompt=True)
        target = step['ids']
        if (not target or target[-1] != STOP or target.count(STOP) != 1
                or tok.decode(target[:-1], clean_up_tokenization_spaces=False) != text):
            raise ValueError('ids')
        suffix = tok.encode("\n", add_special_tokens=False)
        if suffix != [198]:
            raise ValueError("unexpected newline token")
        if len(prefix) + len(target) + 1 > 32768:
            raise ValueError('length')
        yield dict(turn=i, input_ids=prefix+target+suffix, target_start=len(prefix),
                   target_end=len(prefix)+len(target), labels=[-100]*len(prefix)+target+[-100])
        history.extend([dict(role='assistant', content=prose, tool_calls=[dict(type='function',
                        function=dict(name='execute_code', arguments={'code': code}))]),
                        dict(role='tool', content=step['obs'])])


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('inventory','tokenizer','out'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    if tok.eos_token_id != STOP:
        raise ValueError('stop')
    a.out.mkdir(mode=0o700)
    seen = set()
    report = {}
    for i, row in enumerate(pq.read_table(a.inventory, filters=[('selected','=',True)]).to_pylist()):
        t = verified(row,i,seen)
        if not (row['v4_pass'] and t['exact'] and t['complete'] and t['steps']):
            raise ValueError('selection')
        group = 'controls' if row['control'] else 'held' if row['blind_status']=='reject' else 'delegation'
        try:
            rows = list(windows(t,tok))
        except ValueError as exc:
            report[row['id']] = dict(error=str(exc))
            continue
        with (a.out / f'{group}.jsonl').open('a') as out:
            for w in rows:
                out.write(json.dumps(dict(trace_id=row['id'],family=row['family'],**w))+'\n')
        report[row['id']] = dict(group=group, turns=len(rows))
    (a.out/'manifest.json').write_text(json.dumps(dict(transformers=transformers.__version__,
        input_sha256=hashlib.sha256(a.inventory.read_bytes()).hexdigest(),
        template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest(), traces=report)))


if __name__ == '__main__':
    main()
