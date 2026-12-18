import json
import unittest

from build_managed_finance import MODES, RECIPE, generate
from loogle_datagen.managed_finance import guide, score


class FinanceTest(unittest.TestCase):
    def test_difficulty(self):
        recipe = json.loads(RECIPE.read_bytes())
        self.assertEqual(len(set(recipe["launch_order"])), 100)
        recipe["launch_order"] = [96, 97, 98]
        for case, _seed, n in generate(recipe):
            j = case["task_id"]
            self.assertEqual(n, 4 + (j // 3 + j % 3) % 3)
            self.assertEqual(case["context"].count("Disclosure A:"), n)
            self.assertEqual(score(case["grade"]["gold_answer"], **case["grade"]), 1)

    def test_shards(self):
        for j, mode in enumerate(MODES):
            suggestion = guide("finance", mode, 2, [], [], task_id=j)
            self.assertIn("def launch(", suggestion)
            self.assertNotIn("def launch(", guide("finance", mode, 8, [], [], task_id=j))
