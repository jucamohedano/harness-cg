import unittest
from unittest.mock import Mock

from loogle_datagen import managed_game as game


def hint(turn, *events):
    return game.guide('game', None, turn, events, [], task_id=0)


class GameGuideTest(unittest.TestCase):
    def test_reference_only_then_local_rows(self):
        query = Mock(return_value='handle')
        state = dict(context="""[T]X has planted the bomb at A.
Fantastic! [CT]Y successfully defused the bomb at A.
The round has ended. Side CT won!
[T]X took down player [CT]Y with a C4.
The round has ended. Side T won!
[CT]Y took down player [T]X with a rifle.
[CT]Y took down player [T]X with a rifle.
The round has ended. Side CT won!""", ref=1, opts={'A': 3, 'B': 2},
                     rlm_query=query, print=Mock())
        pending = dict(launch_turn=1, collect_turn=None)
        for note in (hint(1), hint(2, pending)):
            exec(note.split('\n', 2)[2], state)
        query.assert_called_once()
        self.assertFalse(query.call_args.kwargs['blocking'])
        self.assertNotIn('with a C4.', query.call_args.args[0])
        self.assertEqual(state['features'](1)[:4], ('CT', 0, True, True))
        self.assertEqual(state['rows']['A'][:4], ('CT', 1, False, False))
        self.assertEqual(state['rows']['B'][-1], ['with a C4.'])
        self.assertIn('rlm_wait(h)', hint(3, pending))

    def test_one_targeted_review_and_deadline(self):
        done = dict(launch_turn=1, collect_turn=3)
        review = dict(launch_turn=4, collect_turn=None)
        self.assertIn(game._REVIEW, hint(4, done))
        self.assertIn(game._REPAIR, hint(5, done, review))
        review['collect_turn'] = 5
        self.assertIn(game._FINISH, hint(6, done, review))
        self.assertIn(game._LAST, hint(8, done))
        self.assertNotIn(game._REVIEW, hint(6, dict(done, collect_turn=5)))

    def test_no_hidden_mode_or_task_selection(self):
        self.assertEqual(hint(1), game.guide('game', 'unused', 1, [], [], task_id=19))
