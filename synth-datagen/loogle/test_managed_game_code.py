import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from build_managed_game_code import build


class ManagedCases(unittest.TestCase):
    def test_recipes(self):
        for name, n, samples in [("bon2", 20, 2), ("levels", 24, 1)]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                recipe = json.loads((Path(__file__).parent / "recipes" / f"managed_game_code_{name}.json").read_text())
                build(recipe, out)
                plan = json.loads((out / "plan.json").read_text())
                self.assertEqual(plan["attempts"], 2 * n * samples)
                self.assertEqual(sorted(plan["execution_order"]), list(range(2 * n * samples)))
                self.assertEqual(len(plan["cases"]), 2 * n)
                for i, row in enumerate(plan["cases"]):
                    raw = (out / row["path"]).read_bytes()
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), row["sha256"])
                    self.assertEqual(json.loads(raw)["task_id"], i)
                    if name == "levels":
                        level = recipe["levels"][i % 3]
                        self.assertEqual(row["tier"], level["tier"])
                        if i < n:
                            self.assertIn(row["features"]["traps"], level["traps"])
                        else:
                            self.assertEqual(row["features"]["K"], level["K"])
