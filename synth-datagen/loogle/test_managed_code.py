import json
import unittest
from unittest.mock import Mock

from loogle_datagen.managed_code import guide


def hint(turn, events):
    return guide('code', 'cannot', turn, events, [], task_id=20)


class ManagedCodeTest(unittest.TestCase):
    def test_async_graph_and_node_depth(self):
        context = """<File>: a.py
from b import go as run
raise RuntimeError('never run source')
def start(): run()
def direct(): end()
def end(): end()
<File>: b.py
import a as app
def go(): app.end()
"""
        opts = list(zip('ABCD', ['a.py::start', 'a.py::direct', 'a.py::end', 'b.py::go'],
                        ['a.py::end'] * 4, strict=True))
        wait = Mock(return_value=json.dumps(dict(K=2, opts=opts)))
        env = dict(context=context, rlm_query=Mock(return_value=7), rlm_wait=wait, print=Mock())
        events = []
        exec(hint(1, events).split('\n', 2)[2], env)
        self.assertFalse(env['rlm_query'].call_args.kwargs['blocking'])
        events.append(dict(launch_turn=1, collect_turn=None))
        exec(hint(2, events).split('\n', 2)[2], env)
        wait.assert_not_called()
        exec(hint(3, events).split('\n', 2)[2], env)
        wait.assert_called_once_with(7)
        self.assertEqual(env['strict'], ['A'])
        self.assertEqual(env['walks']['C'], [1, 2, 3, 4])

    def test_optional_review_and_deadline(self):
        events = [dict(launch_turn=1, collect_turn=3)]
        self.assertIn('blocking=False', hint(4, events))
        events.append(dict(launch_turn=4, collect_turn=None))
        self.assertIn('rlm_wait(review)', hint(5, events))
        self.assertNotIn('rlm_query', hint(8, events))
        events[-1]['collect_turn'] = 5
        self.assertNotIn('rlm_query', hint(6, events))
        self.assertIn('FINAL', hint(6, events))
