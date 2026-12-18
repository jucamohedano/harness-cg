import hashlib
import json
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import generate_managed as gm


class Tests(unittest.TestCase):
    def test_sparse(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "plan.json"
            raw = b'{"task_id":3}'
            case = path.with_name("case.json")
            case.write_bytes(raw)
            path.write_text(
                json.dumps(
                    dict(
                        samples_per_task=2,
                        execution_order=[7, 6],
                        attempts=2,
                        seed_base=10,
                        seed_stride=16,
                        cases=[dict(task_id=3, path=case.name, sha256=hashlib.sha256(raw).hexdigest())],
                    )
                )
            )
            self.assertEqual([(i, s, k) for i, _, s, k in gm.attempts(path)], [(7, 1, 122), (6, 0, 106)])
            case.write_bytes(raw + b" ")
            with self.assertRaises(ValueError):
                list(gm.attempts(path))

    def test_teacher(self):
        env = Mock(events=[], _prediction="A", status="done")
        env.step.return_value = "ok"
        env.done = False

        def generate(history, seed):
            self.assertEqual(str(history).count("hint"), 1)
            env.done = seed == 12
            return (
                "<tool_call><function=execute_code><parameter=code>print(1)</parameter></function></tool_call>",
                True,
                [1],
                0,
                1,
                False,
            )

        row = dict(
            task_id=0,
            family="game",
            mode="x",
            question="q",
            context="c",
            grade=dict(gold_answer="A", answer_type="MC", options=["a", "b"]),
        )
        result = gm.play(
            0,
            row,
            0,
            10,
            generate,
            Mock(records=[]),
            Mock(return_value=nullcontext(env)),
            "policy",
            Mock(return_value="hint"),
            gm.adapters("game")[1],
        )
        self.assertTrue(result["exact"])
        self.assertEqual(len(result["steps"]), 2)
        self.assertNotIn("hint", json.dumps(result))

    def test_sampler(self):
        import torch

        scores = torch.arange(40.0).repeat(2, 1)
        choice = gm.Sample(2, [3, 3], "cpu")(torch.zeros(2, 2), scores).argmax(-1)
        self.assertEqual(choice[0], choice[1])
        self.assertGreaterEqual(choice[0], 38)
