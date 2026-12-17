"""Offline integration tests for review_candidates; no model credentials required."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import review_candidates as review

LEGACY = dict(useful_delegation=True, efficient_turns=True, efficient_context=True, grounded=True,
              reason="Used the returned count on turn 2.")
GOOD = dict(LEGACY, appropriate_scheduling=True, trajectory_integrity=True,
            reader_use="model", evidence_turns=[2], contribution="Counted items", downstream_use="Used count",
            factual_check="Consistent with the observation", waste_check="No repeated lookups",
            citations=[dict(source="assistant", turn=2, quote="submit(wait(job))")])


def response(verdict, finish="stop"):
    text = verdict if isinstance(verdict, str) else json.dumps(verdict)
    return NS(choices=[NS(message=NS(content=text), finish_reason=finish)], usage=None)


class OpenEnvReview(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = NS(run=self.root, concurrency=1, judge_model="stub", judge_base_url="http://stub.invalid",
                       judge_json_schema=True, judge_no_thinking=False, judge_max_tokens=512, retry_errors=False,
                       max_turns=6, max_observation_chars=2000, allow_openenv_judge=True, dry_run=False)
        self.create = AsyncMock(return_value=response(GOOD))
        client = NS(chat=NS(completions=NS(create=self.create)), close=AsyncMock())
        factory = patch.object(review, "build_judge_client", return_value=(client, "stub"))
        self.build = factory.start()
        self.addCleanup(factory.stop)
        self.write("config", dict(data="procedural-only", split="train", openenv=True))
        self.candidate(1)

    def write(self, name, obj):
        (self.root / f"{name}.json").write_text(json.dumps(obj))

    def candidate(self, row, *, local=False, chars=100, legacy=False):
        meta = dict(source="procedural-only", split="train", metrics=dict(turns=2, observation_chars=chars))
        if not legacy:
            schedule = [dict(mode="nonblocking", launch_turn=1, collect_turn=2, via="wait", status="completed")]
            meta["openenv"] = dict(id=f"run:{row}", sha256="a" * 64, question_sha256=("d" if local else "b") * 64,
                                   context_sha256="c" * 64, local=local, schedule=[] if local else schedule)
        messages = [dict(role="user", content="Count red items."),
                    dict(role="assistant", content="n = count(items)" if local else "job = launch(items)"),
                    dict(role="assistant", content="submit(n)" if local else "submit(wait(job))")]
        self.write(f"candidate_{row}", dict(meta=meta, messages=messages))
        self.write(f"trace_{row}", dict(sub_calls=[] if local else [dict(reply="3")]))

    def rows(self, name="sft_reviewed"):
        return [json.loads(line) for line in (self.root / f"{name}.jsonl").read_text().splitlines()]

    async def test_direct_openenv_turn_numbers(self):
        self.args.judge_base_url = None
        self.args.judge_json_schema = False
        self.build.return_value = (self.build.return_value[0], "gpt-5.4-mini")
        await review.main(self.args)
        kw = self.create.call_args.kwargs
        self.assertFalse(kw["store"])
        schema = kw["response_format"]["json_schema"]["schema"]
        self.assertEqual(schema["properties"]["evidence_turns"]["items"]["maximum"], 2)
        root = json.loads(kw["messages"][-1]["content"])["root"]
        self.assertEqual([x["root_turn"] for x in root if x["role"] == "assistant"], [1, 2])

    async def test_authorization_and_dry_run(self):
        self.args.allow_openenv_judge = False
        with self.assertRaises(ValueError):
            await review.main(self.args)
        self.args.dry_run = True
        await review.main(self.args)
        self.build.assert_not_called()
        self.assertFalse((self.root / "quality_reviews.json").exists())

    async def test_best_per_question_and_controls(self):
        self.candidate(2, chars=50)
        self.candidate(3, local=True)
        control = dict(GOOD, useful_delegation=False, reader_use="none", reason="Computed locally.",
                       citations=[dict(source="assistant",turn=2,quote="submit(n)")])
        self.create.side_effect = [response(GOOD), response(GOOD), response(control)]
        await review.main(self.args)
        self.assertEqual([x["meta"]["openenv"]["id"] for x in self.rows()], ["run:2"])
        self.assertEqual([x["meta"]["openenv"]["id"] for x in self.rows("local_controls")], ["run:3"])

    async def test_cache_and_changed_evidence(self):
        await review.main(self.args)
        await review.main(self.args)
        self.create.assert_awaited_once()
        kwargs = self.create.await_args.kwargs
        schema = kwargs["extra_body"]["structured_outputs"]["json"]
        self.assertEqual(set(schema["required"]), set(GOOD))
        evidence = json.loads(kwargs["messages"][-1]["content"])
        self.assertEqual(evidence["schedule"][0]["collect_turn"], 2)
        self.assertEqual(self.rows()[0]["meta"]["quality_review"]["reader_use"], "model")
        self.write("trace_1", dict(sub_calls=[dict(reply="unknown")]))
        self.create.return_value = response(dict(GOOD, grounded=False))
        await review.main(self.args)
        self.assertEqual(self.create.await_count, 2)
        self.assertEqual(self.rows(), [])

    async def test_malformed_and_unsupported_reviews_fail_closed(self):
        replies = [response("{"), response(LEGACY), response(GOOD, "length")]
        replies.extend(response(dict(GOOD, **change)) for change in (
            dict(grounded="true"), dict(waste_check=""),
            dict(citations=[dict(source="assistant", turn=2, quote="invented text")]), dict(evidence_turns=[True]), dict(evidence_turns=[3]),
            dict(reader_use="unclear"), dict(trajectory_integrity=False), dict(appropriate_scheduling=False)))
        for row in range(2, len(replies) + 1):
            self.candidate(row)
        self.create.side_effect = replies
        await review.main(self.args)
        reviews = json.loads((self.root / "quality_reviews.json").read_text())
        self.assertEqual([r["accepted"] for r in reviews], [False] * len(replies))
        self.assertEqual(self.create.await_count, len(replies))
        self.assertEqual(self.rows(), [])

    async def test_legacy_without_openenv_fields_or_opt_in(self):
        self.write("config", dict(data="procedural-only", split="train"))
        self.candidate(1, legacy=True)
        self.args.allow_openenv_judge = False
        self.create.return_value = response(LEGACY)
        await review.main(self.args)
        self.assertEqual(len(self.rows()), 1)
        self.assertNotIn("reader_use", review.review_json_schema()["properties"])


if __name__ == "__main__":
    unittest.main()
