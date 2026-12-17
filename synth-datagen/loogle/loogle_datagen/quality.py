"""Keep full delegation examples distinct from context-only-prefix repair targets."""
import copy


def review_json_schema(*, openenv=False):
    booleans = ("useful_delegation", "appropriate_delegation", "efficient_turns", "efficient_context", "grounded",
                "recovery_behavior", "timely_submission", "observed_failure", "changed_approach", "deadline_finish")
    strings = ("failure_evidence_quote", "acknowledgment_and_prevention_quote", "reason")
    if openenv:
        booleans = ('useful_delegation', 'efficient_turns', 'efficient_context', 'grounded',
                    'appropriate_scheduling', 'trajectory_integrity')
        strings = ('contribution', 'downstream_use', 'factual_check', 'waste_check', 'reason')
    properties = {key: {"type": "boolean"} for key in booleans}
    properties.update({key: {"type": "string"} for key in strings})
    if openenv:
        properties['citations'] = {
            'type': 'array', 'minItems': 1, 'items': {
                'type': 'object', 'additionalProperties': False,
                'properties': {
                    'source': {'type': 'string', 'enum': ['assistant', 'tool']},
                    'turn': {'type': 'integer', 'minimum': 1}, 'quote': {'type': 'string'},
                }, 'required': ['turn', 'source', 'quote'],
            },
        }
        properties['reader_use'] = {'type': 'string', 'enum': ['python', 'model', 'mixed', 'none', 'unclear']}
        properties['evidence_turns'] = {'type': 'array', 'items': {'type': 'integer', 'minimum': 1}}
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def require_rollout_models(meta, allowed):
    if allowed and (meta.get("model") not in allowed or meta.get("reader_model") not in allowed):
        raise ValueError("root/child rollout model violates the requested model policy")


def prepare_reasoning_export(sample, *, drop_reasoning=False):
    if sample["meta"].get("reasoning_hint_leak") and not drop_reasoning:
        raise ValueError("privileged hint leaked into reasoning; export must drop reasoning")
    if not drop_reasoning:
        return sample
    clean = copy.deepcopy(sample)
    removed = sum(bool(m.get("reasoning_content")) for m in clean["messages"])
    for key in ("messages", "prompt", "completion"):
        for message in clean.get(key, []):
            message.pop("reasoning_content", None)
    clean["meta"]["reasoning_export_policy"] = "drop"
    clean["meta"]["reasoning_turns_removed"] = removed
    return clean


def quality_passes(review, *, recovery=False, continuation=False, focus="backtrack", openenv=None, turns=None):
    keys = ["efficient_turns", "efficient_context", "grounded",
            "appropriate_delegation" if continuation else "useful_delegation"]
    if openenv is not None:
        local = openenv['local']
        use = review.get('reader_use')
        cited = review.get('evidence_turns')
        if not (isinstance(cited, list) and cited and all(type(n) is int and 1 <= n <= turns for n in cited)):
            return False
        if not all(isinstance(review.get(k), str) and review[k].strip()
                   for k in ('contribution', 'downstream_use', 'factual_check', 'waste_check', 'reason')):
            return False
        if local:
            if use != 'none' or review.get('useful_delegation') is not False:
                return False
            keys.remove('useful_delegation')
        elif use not in ('python', 'model', 'mixed') or not any(e['collect_turn'] for e in openenv['schedule']):
            return False
        keys += ['appropriate_scheduling', 'trajectory_integrity']
    if recovery:
        keys += ["recovery_behavior", "timely_submission"]
    if continuation:
        keys += ["deadline_finish"] if focus == "deadline" else ["observed_failure", "changed_approach"]
    return all(review.get(key) is True for key in keys)
