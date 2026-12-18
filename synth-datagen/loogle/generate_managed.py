"""Run local teacher rollouts. Use a trusted external WASI runtime and private output outside Git."""

import argparse
import hashlib
import json
import os
import re
import runpy
import sys
import time
from functools import cache
from pathlib import Path

MAX_NEW = 4096
MAX_PROMPT = 16384


@cache
def native_score():
    path = Path(__file__).resolve().parents[2] / "environments/synthetic/loogle_v2/loogle_v2_synth/scoring.py"
    return runpy.run_path(str(path))["score_answer"]


def adapters(family):
    if family in ("game", "code"):
        from loogle_datagen import managed_code, managed_game

        return (managed_game if family == "game" else managed_code).guide, native_score()
    from loogle_datagen import managed_finance

    return managed_finance.guide, managed_finance.score


def attempts(path):
    plan = json.loads(path.read_bytes())
    order = plan["execution_order"]
    cases = {c["task_id"]: c for c in plan["cases"]}
    n = plan["samples_per_task"]
    expected = {task * n + s for task in cases for s in range(n)}
    if n < 1 or len(order) != plan["attempts"] or sorted(order) != sorted(expected):
        raise ValueError("invalid execution order")
    for i in order:
        task, sample = divmod(i, n)
        meta = cases[task]
        raw = (path.parent / meta["path"]).read_bytes()
        row = json.loads(raw)
        if row["task_id"] != task or hashlib.sha256(raw).hexdigest() != meta["sha256"]:
            raise ValueError("case mismatch")
        yield i, row, sample, plan["seed_base"] + plan["seed_stride"] * i


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "execute_code",
            "description": "Execute Python in the persistent REPL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python source to execute. Use context to access the benchmark input.",
                    }
                },
                "required": ["code"],
            },
            "return": {
                "type": "string",
                "description": "The printed output, a short execution error, or a submission status.",
            },
        },
    }
]


def action(text):
    if text.count("<tool_call>") != 1:
        return None
    m = re.fullmatch(
        r"(.*?)<tool_call>\s*<function=execute_code>\s*<parameter=code>\n?(.*?)</parameter>\s*</function>\s*</tool_call>\s*",
        text,
        re.S,
    )
    if not m or not m[2].strip():
        return None
    return m[1].strip(), m[2].rstrip("\n")


SYSTEM = """Solve the task in a persistent Python REPL. The long source document is the string context. Call execute_code once per turn. Print short observations. Submit FINAL(value) or set answer['content'] and answer['ready']=True. Readers only see the prompt you send. Use short excerpts. llm_query_batched(prompts) returns replies in order. At most eight reader calls total, up to four at once. """


def play(i, row, sample, seed, generate, reader, episode, policy, guide, score):
    task_id = row["task_id"]
    family = row["family"]
    mode = row["mode"]
    system = SYSTEM + policy
    history = [dict(role="system", content=system), dict(role="user", content=row["question"])]
    start = len(reader.records)
    steps = []
    complete = True
    with episode(row, reader.chat_factory, nonblocking=True, max_children=8, timeout_s=240) as env:
        for turn in range(1, 9):
            history.append(dict(role="user", content=f"Turn {turn}/8:"))
            hint = guide(family, mode, turn, env.events, steps, task_id=task_id)
            teacher = [dict(m) for m in history]
            teacher[-1]["content"] += "\n" + hint
            text, stop, ids, begin, end, cut = generate(teacher, seed + turn)
            if cut:
                complete = False
                break
            step = dict(turn=turn, start=begin, end=end, text=text, stop=stop, ids=ids)
            steps.append(step)
            parsed = action(text) if stop else None
            if not parsed:
                break
            prose, code = parsed
            step["code"] = code
            obs = env.step(code)
            step.update(obs=obs, step_end=time.monotonic())
            if env.done:
                break
            history.extend(
                [
                    dict(
                        role="assistant",
                        content=prose,
                        tool_calls=[
                            dict(type="function", function=dict(name="execute_code", arguments={"code": code}))
                        ],
                    ),
                    dict(role="tool", content=obs),
                ]
            )
    reader.drain()
    prediction = env._prediction
    grade = row["grade"]
    reward = (
        score(
            "" if prediction is None else str(prediction),
            str(grade["gold_answer"]),
            grade["answer_type"],
            grade["options"],
        )
        if complete
        else None
    )
    return dict(
        idx=i,
        task_id=task_id,
        sample=sample,
        seed=seed,
        family=family,
        mode=mode,
        question=row["question"],
        context=row["context"],
        system=system,
        teacher="rlm",
        steps=steps,
        events=env.events,
        reader=reader.records[start:],
        prediction=prediction,
        exact=(reward == 1.0 and prediction is not None),
        reward=reward,
        status=env.status,
        complete=complete,
    )


class Sample:
    # Draw independently per case/turn, not by position in a timing-dependent batch.
    # Return one finite logit so HF argmax consumes the already sampled token.
    def __init__(self, width, seeds, device):
        import torch

        self.width = width
        self.u = torch.stack([torch.rand(MAX_NEW, generator=torch.Generator().manual_seed(seed)) for seed in seeds]).to(
            device
        )

    def __call__(self, input_ids, scores):
        generated = input_ids[:, self.width :]
        top, ids = scores.topk(20, dim=-1)
        probs = (top / 0.8).softmax(-1)
        cdf = probs.cumsum(-1)
        probs = probs.masked_fill(cdf - probs >= 0.9, 0)
        cdf = probs.cumsum(-1)
        threshold = self.u[:, generated.shape[1], None] * cdf[:, -1:]
        pos = (cdf <= threshold).sum(-1, keepdim=True)
        choice = ids.gather(1, pos.minimum((probs > 0).sum(-1, keepdim=True) - 1))
        return scores.fill_(float("-inf")).scatter_(1, choice, 0.0)


def generator(model, tok):
    import torch
    from transformers import GenerationConfig

    eos = tok.eos_token_id
    cfg = GenerationConfig(
        do_sample=False,
        eos_token_id=eos,
        pad_token_id=tok.pad_token_id,
        use_cache=True,
        disable_compile=True,
        max_new_tokens=MAX_NEW,
    )

    @torch.inference_mode()
    def generate(history, seed):
        ids = tok.apply_chat_template(
            history, tools=TOOLS, enable_thinking=False, tokenize=True, return_dict=False, add_generation_prompt=True
        )
        begin = time.monotonic()
        if len(ids) > MAX_PROMPT:
            return "", False, [], begin, begin, True
        x = torch.tensor([ids], device=model.device)
        seq = model.generate(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            generation_config=cfg,
            logits_to_keep=1,
            logits_processor=[Sample(len(ids), [seed], model.device)],
        )
        tail = seq[0, len(ids) :].tolist()
        end = time.monotonic()
        stop = bool(tail and tail[-1] == eos)
        text = tok.decode(tail[:-1] if stop else tail, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return text, stop, tail, begin, end, not stop and len(tail) < MAX_NEW

    return generate


def load(path, device, tokenizer=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer or path, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            use_safetensors=True,
            use_kernels=False,
            attn_implementation="sdpa",
            dtype=torch.bfloat16,
            device_map={"": device},
        )
        .eval()
        .requires_grad_(False)
    )
    return model, tok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "runtime-dir", "teacher", "reader", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--reader-device", default="cuda:1")
    args = parser.parse_args()
    os.umask(0o077)
    for module in ("managed_finance", "policy", "teacher_reader"):
        if not (args.runtime_dir / (module + ".py")).is_file():
            parser.error(f"missing runtime module: {module}")
    sys.path.insert(0, str(args.runtime_dir.resolve()))
    from managed_finance import ManagedFinanceEpisode
    from policy import MANAGED
    from teacher_reader import Reader

    generate = generator(*load(args.teacher, args.device, args.tokenizer))
    child = load(args.reader, args.reader_device)
    args.output.mkdir(parents=True, exist_ok=True)
    for i, row, sample, seed in attempts(args.plan):
        with Reader(*child) as reader:
            result = play(
                i, row, sample, seed, generate, reader, ManagedFinanceEpisode, MANAGED, *adapters(row["family"])
            )
        data = json.dumps(result, allow_nan=False).encode()
        with (args.output / f"rlm-{i:03d}.json").open("xb") as f:
            f.write(data)


if __name__ == "__main__":
    main()
