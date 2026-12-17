import unittest

if __package__:
    from . import summarize
else:
    import summarize


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.receipt = dict(
            tag="a",
            idx=1,
            question="a" * 64,
            context="b" * 64,
            exact=True,
            old=False,
            turns=3,
        )
        self.facts = {"a:1": dict(launch=1, read=1, errors=0, unread=0, tokens=100)}
        self.review = dict(
            tag="a",
            idx=1,
            scores="YYYYYYY",
            channel="model",
            role="solve",
            turns=[1, 2],
            reason="Result used in answer.",
        )

    def test_channel_parity(self):
        for channel in ("model", "python", "mixed"):
            with self.subTest(channel=channel):
                review = dict(self.review, channel=channel)
                (row,) = summarize.evaluate([self.receipt], self.facts, [review])
                self.assertEqual(row["decision"], "pass")
                self.assertIs(row["selected"], True)

    def test_local_control_yields_to_delegated_pass(self):
        local = dict(self.receipt, idx=2, old=True)
        review = dict(
            self.review,
            idx=2,
            scores="Y-YYYYY",
            channel="none",
            role="local",
            reason="Solved locally.",
        )
        facts = {"a:2": dict(self.facts["a:1"], launch=0, read=0)}
        (row,) = summarize.evaluate([local], facts, [review])
        self.assertEqual(row["decision"], "control")
        self.assertIs(row["selected"], True)
        rows = summarize.evaluate(
            [local, self.receipt], {**facts, **self.facts}, [review, self.review]
        )
        self.assertEqual([r["id"] for r in rows if r["selected"]], ["a:1"])

    def test_old_pass_preferred_only_for_same_question_and_context(self):
        receipts = [
            self.receipt,
            dict(self.receipt, idx=2, old=True),
            dict(self.receipt, idx=3, context="c" * 64),
            dict(self.receipt, idx=4, question="d" * 64),
        ]
        reviews = [dict(self.review, idx=r["idx"]) for r in receipts]
        facts = {f"a:{i}": self.facts["a:1"].copy() for i in range(1, 5)}
        facts["a:2"]["tokens"] = 200
        rows = summarize.evaluate(receipts, facts, reviews)
        self.assertCountEqual(
            [r["id"] for r in rows if r["selected"]], ["a:2", "a:3", "a:4"]
        )

    def test_unknown_held_until_adjudicated(self):
        reviews = [dict(self.review, scores="YY?YYYY")]
        (row,) = summarize.evaluate([self.receipt], self.facts, reviews)
        self.assertEqual(row["decision"], "hold")
        self.assertIs(row["selected"], False)
        (row,) = summarize.evaluate(
            [self.receipt], self.facts, reviews, {"a:1": self.review}
        )
        self.assertEqual(row["decision"], "pass")
        self.assertIs(row["selected"], True)

    def test_failed_score_rejected(self):
        reviews = [dict(self.review, scores="YYNYYYY")]
        (row,) = summarize.evaluate([self.receipt], self.facts, reviews)
        self.assertEqual(row["decision"], "reject")
        self.assertIs(row["selected"], False)

    def test_missing_or_duplicate_review(self):
        for count in (0, 2):
            with self.subTest(count=count), self.assertRaises(ValueError):
                summarize.evaluate([self.receipt], self.facts, [self.review] * count)


if __name__ == "__main__":
    unittest.main()
