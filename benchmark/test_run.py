"""Regression tests for sharing work across historical chess predictors."""

import sys
import unittest

from benchmark import run

sys.path.append(str(run.ROOT / run.PROJECT / ".deps"))
import chess


class SharingTests(unittest.TestCase):
    def test_wrapped_rule_depends_on_selector_and_implementation(self):
        def selector(piece):
            return lambda context: context[piece]

        def wrap(condition, implementation):
            def rule(context):
                return implementation(condition(context))
            return rule

        def key(piece, implementation):
            return run.function_key(wrap(selector(piece), implementation), {})

        def first(moves):
            return moves[0]

        def last(moves):
            return moves[-1]

        self.assertEqual(key(chess.PAWN, first), key(chess.PAWN, first))
        self.assertNotEqual(key(chess.PAWN, first), key(chess.KNIGHT, first))
        self.assertNotEqual(key(chess.PAWN, first), key(chess.PAWN, last))
        self.assertNotEqual(key(True, first), key(1, first))

    def test_recursive_helper_depends_on_piece_values(self):
        def key(value):
            namespace = {"PIECE_VALUES": {1: value}, "__name__": "model_test.rules.geometry"}
            exec("def gain(n): return PIECE_VALUES[1] + gain(n-1) if n else 0", namespace)
            return run.function_key(namespace["gain"], {})

        self.assertEqual(key(1), key(1))
        self.assertNotEqual(key(1), key(2))

    def test_child_history_is_independent(self):
        original = chess.Board()
        fast = run.scoring_board(original)
        for move in ("g1f3", "g8f6", "f3g1", "f6g8", "e2e4"):
            original.push_uci(move)
            fast.push_uci(move)
        for stack in (False, True, 1, 4):
            expected = original.copy(stack=stack)
            child = fast.copy(stack=stack)
            self.assertEqual(child.move_stack, expected.move_stack)
            self.assertEqual(child.ep_square, expected.ep_square)
            while expected.move_stack:
                self.assertEqual(child.pop(), expected.pop())
                self.assertEqual(child.fen(), expected.fen())
                self.assertEqual(child.is_repetition(2), expected.is_repetition(2))
            self.assertEqual(fast.move_stack, original.move_stack)
            self.assertEqual(fast.fen(), original.fen())


if __name__ == "__main__":
    unittest.main()
