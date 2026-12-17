"""Text-only evidence for prepared OpenEnv samples. No execution or verdicts."""
from hashlib import sha256


def _turns(sample):
    turns = []
    for msg in sample['messages']:
        if msg['role'] == 'assistant':
            turns.append({'assistant': [msg['content']], 'tool': []})
        elif msg['role'] == 'tool' and turns:
            turns[-1]['tool'].append(msg['content'])
    return turns


def _repeats(groups):
    return [dict(sha256=key, count=len(ids), turns=ids)
            for key, ids in groups.items() if len(ids) > 1]


def _record(groups, text, turn):
    groups.setdefault(sha256(text.encode()).hexdigest(), []).append(turn)


def diagnostics(sample, trace):
    """Repeated code lines and whole dumps are lexical hints, not semantic matches."""
    schedule = sample['meta']['openenv']['schedule']
    prompts, computations, dumps = {}, {}, {}
    sizes = []
    for turn, row in enumerate(_turns(sample), 1):
        sizes.append(sum(map(len, row['tool'])))
        for obs in row['tool']:
            if len(obs.strip()) >= 512:
                _record(dumps, obs.strip(), turn)
        for line in row['assistant'][0].splitlines():
            line = line.strip()
            if (len(line) >= 24 and not line.startswith(('#', '```'))
                    and any(op in line for op in ('=', '(', '[', ' for '))):
                _record(computations, line, turn)

    calls = trace.get('complete_sub_calls', trace.get('sub_calls', []))
    for call in calls:
        prompt = call.get('prompt')
        if isinstance(prompt, str) and prompt.strip():
            i = call.get('schedule_index')
            # Unlinked parallel calls have no reliable launch turn.
            event = schedule[i] if type(i) is int and 0 <= i < len(schedule) else {}
            _record(prompts, prompt, event.get('launch_turn'))
    pending = [e['launch_turn'] for e in schedule if e.get('collect_turn') is None]
    return dict(observation_chars_by_turn=sizes, call_count=len(calls),
                repeated_calls=_repeats(prompts), repeated_computation=_repeats(computations),
                repeated_dumps=_repeats(dumps), uncollected_launch_turns=pending)


def index_evidence(sample):
    """Assign stable IDs to root actions and nonempty observations, not to private subcalls."""
    transcript = []
    turn = obs = 0
    for msg in sample['messages']:
        role = msg['role']
        item = {'role': role, 'content': msg['content']}
        if role == 'assistant':
            turn += 1
            obs = 0
            item.update(root_turn=turn, evidence_id=f'T{turn}-A1')
        elif role == 'tool':
            if not turn:
                raise ValueError('Observation before first action')
            obs += 1
            item['root_turn'] = turn
            if msg['content'].strip():
                item['evidence_id'] = f'T{turn}-O{obs}'
        transcript.append(item)
    if not turn:
        raise ValueError('No root actions')
    return transcript


def evidence_ids(transcript):
    return [m['evidence_id'] for m in transcript if 'evidence_id' in m]


def validate_anchors(review, transcript, info):
    """Resolve references against this episode. Citation validity is not semantic agreement."""
    ids = review.get('evidence_ids') if isinstance(review, dict) else None
    if not isinstance(ids, list) or not ids or not all(isinstance(x, str) for x in ids):
        return False
    index = {x['evidence_id']: x for x in transcript if 'evidence_id' in x}
    if not set(ids) <= index.keys():
        return False
    actions = [index[i]['root_turn'] for i in ids if index[i]['role'] == 'assistant']
    if not actions:
        return False
    if info['local'] or review.get('useful_delegation') is not True:
        return True
    reads = [e['collect_turn'] for e in info['schedule'] if e.get('collect_turn') is not None]
    if not reads or max(actions) < min(reads):
        return False
    if review.get('reader_use') in ('model', 'mixed'):
        return any(index[i]['role'] == 'tool' and min(reads) <= index[i]['root_turn'] < max(actions) for i in ids)
    return True
