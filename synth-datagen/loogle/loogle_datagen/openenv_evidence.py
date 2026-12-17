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


def validate_anchors(review, sample, trace):
    """Require literal evidence in the cited message, never in private reader replies."""
    citations = review.get('citations') if isinstance(review, dict) else None
    if not isinstance(citations, list) or not citations:
        return False
    turns = _turns(sample)
    for citation in citations:
        if not isinstance(citation, dict):
            return False
        turn, source, quote = (citation.get(k) for k in ('turn', 'source', 'quote'))
        if (type(turn) is not int or not 1 <= turn <= len(turns)
                or source not in ('assistant', 'tool') or not isinstance(quote, str)
                or len(quote.strip()) < 8 or not any(c.isalnum() for c in quote)
                or not any(quote in text for text in turns[turn - 1][source])):
            return False
    return True
