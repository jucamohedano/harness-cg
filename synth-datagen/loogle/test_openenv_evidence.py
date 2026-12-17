import json
import unittest

from loogle_datagen.openenv_evidence import diagnostics, validate_anchors


class Evidence(unittest.TestCase):
    def test_repeats(self):
        schedule = [dict(launch_turn=1, collect_turn=2), dict(launch_turn=2, collect_turn=None)]
        pair = [dict(role='assistant', content='total = sum(row.value for row in rows)'),
                dict(role='tool', content='x' * 600)]
        sample = dict(messages=pair * 2, meta=dict(openenv=dict(schedule=schedule)))
        calls = [dict(prompt='private prompt', schedule_index=1), dict(prompt='private prompt')]
        result = diagnostics(sample, dict(complete_sub_calls=calls, sub_calls=calls))
        self.assertNotIn('private prompt', json.dumps(result))
        self.assertEqual(result['observation_chars_by_turn'], [600, 600])
        self.assertEqual(result['uncollected_launch_turns'], [2])
        self.assertEqual(result['repeated_calls'][0]['turns'], [2, None])
        for key in ('repeated_computation', 'repeated_dumps'):
            self.assertEqual(result[key][0]['turns'], [1, 2])

    def test_exact_anchors(self):
        sample = dict(messages=[dict(role='assistant', content='print(count)'),
                                dict(role='tool', content='total count: 25'),
                                dict(role='assistant', content='submit(count)')])
        a = dict(source='tool', turn=1, quote='count: 25')
        b = dict(source='assistant', turn=2, quote='submit(count)')
        self.assertTrue(validate_anchors(dict(citations=[a, b]), sample, {}))
        for bad in ([], [a, None], [dict(a, turn=True)], [a, dict(b, turn=1)],
                    [dict(a, source='assistant')], [dict(a, quote='25')], [dict(a, quote='Count: 25')]):
            self.assertFalse(validate_anchors(dict(citations=bad), sample, {}))
