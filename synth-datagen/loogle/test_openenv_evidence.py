import json
import unittest

from loogle_datagen.openenv_evidence import diagnostics, evidence_ids, index_evidence, validate_anchors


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

    def test_indexed_anchors(self):
        transcript = index_evidence(dict(messages=[
            dict(role='system', content='not evidence'), dict(role='user', content='T2-A1'),
            dict(role='assistant', content='print(wait(job))'), dict(role='tool', content=''),
            dict(role='tool', content='a verdict'), dict(role='assistant', content='submit(result)')]))
        info = dict(local=False, schedule=[dict(collect_turn=1)])
        self.assertEqual(evidence_ids(transcript), ['T1-A1', 'T1-O2', 'T2-A1'])
        def valid(ids, use='model'):
            return validate_anchors(dict(evidence_ids=ids, reader_use=use, useful_delegation=True), transcript, info)
        self.assertTrue(valid(['T1-O2', 'T2-A1']))
        self.assertTrue(valid(['T1-A1'], 'python'))
        self.assertFalse(valid(['T1-A1'], 'mixed'))
        self.assertTrue(valid(['T1-O2', 'T2-A1'], 'mixed'))
        for bad in ([], [None], ['T1-O2'], ['T1-O1', 'T2-A1'], ['T2-A1'], ['T1-A1','T1-O2'], ['T3-A1']):
            self.assertFalse(valid(bad))
