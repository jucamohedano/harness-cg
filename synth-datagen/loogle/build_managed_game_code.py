"""Build deterministic game/code cases and a managed rollout plan offline."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


def generators():
    # Avoid importing the environment runtime; only its record constructor is needed.
    src = Path(__file__).resolve().parents[2] / "environments/synthetic"
    common = ModuleType("synth_common")
    common.__path__ = [str(src / "synth_common/synth_common")]
    pkg = ModuleType("_loogle")
    pkg.__path__ = [str(src / "loogle_v2/loogle_v2_synth")]
    with patch.dict(
        sys.modules,
        {"synth_common": common, "synth_common.envkit": SimpleNamespace(Generated=SimpleNamespace), "_loogle": pkg},
    ):
        from _loogle.code import generate_code
        from _loogle.game import generate_game
        from _loogle.scoring import score_answer

        return generate_game, generate_code, score_answer


def depth(graph, start, target):
    seen = {start}
    queue = [(start, 1)]
    for node, d in queue:
        if node == target:
            return d
        for callee in graph[node]:
            if callee not in seen:
                seen.add(callee)
                queue.append((callee, d + 1))


def make_case(recipe, i, tools):
    generate_game, generate_code, score_answer = tools
    j = i % recipe["per_family"]
    game = i < recipe["per_family"]
    family = "game" if game else "code"
    kind = "rule" if game else ("cannot", "pair")[j % 2]
    levels = recipe.get("levels", [])
    window = recipe.get("search_window", 1)
    start = recipe[family + "_seed"] + j * window
    kwargs = {}
    metadata = {}
    if levels:
        level = levels[j % len(levels)]
        size = level["rounds" if game else "modules"]
        kwargs["rounds" if game else "n_mod"] = (size, size)
    for seed in range(start, start + window):
        info = dict(synth_split="train", synth_seed=seed, _kind=kind)
        x = (generate_game if game else generate_code)(info, **kwargs)
        h = x.hidden
        opts, q = h["options"], h["q"]
        if not levels:
            break
        if game:
            ref = q["conditions"][str(q["round"])]
            traps = sum(v != ref and v[0] == ref[0] for v in q["conditions"].values())
            if traps not in level["traps"]:
                continue
            features = dict(rounds=size, traps=traps)
        else:
            if q["K"] != level["K"]:
                continue
            features = dict(modules=size, K=q["K"], nodes=len(h["callees"]))
        metadata.update(tier=level["tier"], features=features)
        break
    else:
        raise ValueError(f"No matching seed for task {i}")
    assert h["answer_type"] == "MC" and h["kind"] == (kind if game else "cg-" + kind)
    if game:
        question = "\n".join([h["question"], *opts])
        facts = [h["facts"][key] for key in x.required_ids]
        ends = {str(d[0]): d[1:] for _, d, _ in facts}
        assert len(ends) == x.context.count("The round has ended.")
        assert all(ends[n] == v for n, v in q["conditions"].items())
        matches = [o[0] for o in opts if ends[o.split()[-1]] == ends[str(q["round"])]]
    else:
        question = x.root_prompt
        matches = []
        for o in opts:
            key = o[3:] if kind == "cannot" else o[4:-1]
            a, b = (key, q["target"]) if kind == "cannot" else key.split(" , ")
            d = depth(h["callees"], a, b)
            assert d == q["depths"][key]
            if d > q["K"]:
                matches.append(o[0])
    assert "".join(o[0] for o in opts) == "ABCD"
    assert matches == [x.gold] == [o[0] for o in opts if score_answer(o[0], x.gold, "MC", opts) == 1]
    grade = dict(gold_answer=x.gold, answer_type="MC", options=opts)
    identity = dict(task_id=i, family=family, mode=kind)
    case = dict(**identity, context=x.context, question=question, grade=grade)
    row = dict(**identity, **metadata, synth_seed=seed, path=f"cases/{i:02}.json")
    return case, row


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()


def build(recipe, out):
    if not __debug__:
        raise RuntimeError("Case validation requires assertions")
    tools = generators()
    n = recipe["per_family"]
    samples = recipe["samples_per_task"]
    if min(n, samples, recipe["seed_stride"]) < 1:
        raise ValueError("Counts and seed stride must be positive")
    if (out / "plan.json").exists():
        raise FileExistsError(out / "plan.json")
    (out / "cases").mkdir(parents=True, mode=0o700)
    rows = []
    for i in range(2 * n):
        case, row = make_case(recipe, i, tools)
        raw = encode(case)
        row["sha256"] = hashlib.sha256(raw).hexdigest()
        (out / row["path"]).write_bytes(raw)
        rows.append(row)
    # Attempt index = samples_per_task * task_id + sample, independent of order.
    order = [samples * t + s for j in range(n) for t in (j, j + n) for s in range(samples)]
    plan = dict(
        questions=len(rows),
        attempts=len(order),
        samples_per_task=samples,
        seed_base=recipe["seed_base"],
        seed_stride=recipe["seed_stride"],
        execution_order=order,
        cases=rows,
    )
    (out / "plan.json").write_bytes(encode(plan))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    build(json.loads(args.recipe.read_text()), args.out)
