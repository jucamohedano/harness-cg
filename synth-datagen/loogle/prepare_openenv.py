"""Prepare private review inputs from a local OpenEnv train archive (requires pyarrow)."""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

IDENTITY = ['id', 'sha256', 'question_sha256', 'context_sha256']


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def verified(row, index, seen):
    raw = row['trace_json']
    t = json.loads(raw)
    tag, _, idx = row['id'].rpartition(':')
    if (row['id'] in seen or not tag or idx != str(t['idx'])
            or row['sha256'] != digest(raw)
            or any(row[k] != t[k] for k in ('family', 'mode'))
            or any(row[k + '_sha256'] != digest(t[k]) for k in ('question', 'context'))):
        raise ValueError(f'archive identity or digest mismatch at row {index}')
    seen.add(row['id'])
    return t


def export(row, t):
    messages = [dict(role='system', content=t['system']), dict(role='user', content=t['question'])]
    for step in t['steps']:
        messages.append(dict(role='assistant', content=step['text']))
        messages.append(dict(role='tool', content=step['obs']))
    metrics = dict(turns=len(t['steps']), observation_chars=sum(len(s['obs']) for s in t['steps']))
    fields = ('launch_turn', 'collect_turn', 'mode', 'via', 'status')
    schedule = [{k: e[k] for k in fields} for e in t['events']]
    calls = []
    for reader in t['reader']:
        call = dict(prompt=reader['prompt'], reply=reader['reply'])
        # Parallel readers can finish out of launch order. Only link unambiguous intervals.
        matches = [i for i, e in enumerate(t['events']) if e.get('end_s') is not None
                   and e['start_s'] <= reader['start'] <= reader['end'] <= e['end_s']]
        if len(matches) == 1:
            call['schedule_index'] = matches[0]
        calls.append(call)
    info = {k: row[k] for k in IDENTITY}
    info.update(local=not (schedule or calls), schedule=schedule)
    meta = dict(source='procedural-only', split='train', metrics=metrics, openenv=info)
    return dict(messages=messages, meta=meta), dict(complete_sub_calls=calls, sub_calls=calls)


def prepare(archive, run):
    run.mkdir(mode=0o700)
    seen = set()
    count = 0
    columns = IDENTITY + ['family', 'mode', 'trace_json']
    with archive.open('rb') as source:
        batches = pq.ParquetFile(source).iter_batches(batch_size=16, columns=columns)
        for index, row in enumerate(row for batch in batches for row in batch.to_pylist()):
            t = verified(row, index, seen)
            if not (t.get('complete') is True and t.get('exact') is True and t.get('status') == 'correct'
                    and t.get('reward') == 1 and t['reward'] is not True
                    and t.get('prediction') is not None and str(t['prediction']).strip()):
                continue
            candidate, trace = export(row, t)
            for name, value in [('candidate', candidate), ('trace', trace)]:
                (run / f'{name}_{index}.json').write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
            count += 1
    config = dict(data='procedural-only', split='train', openenv=True)
    (run / 'config.json').write_text(json.dumps(config), encoding='utf-8')
    print(f'rows={len(seen)} candidates={count}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.run)
