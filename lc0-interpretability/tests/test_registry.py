"""Contracts for adding independent motifs and sharing legal move queries."""

import unittest

import chess

import rules
from rules.core import Context, Explanation, When
from rules.opening.center_support import pawn_challenges_piece_in_own_center
from rules.queries import moves_by
from rules.registry import discover, group_rules, rule


class RegistryTests(unittest.TestCase):
    def test_discovery_ignores_imports_and_helpers(self):
        declared = list(discover(rules.__path__, rules.__name__))
        # The castling rules import this rule to examine an alternative.
        self.assertEqual(declared.count(pawn_challenges_piece_in_own_center), 1)
        self.assertNotIn(moves_by, declared)
        self.assertEqual(tuple(group_rules(declared)), rules.RULES)

    def test_move_query_shared_by_rules_but_scoped_to_one_root(self):
        calls = []
        batches = []

        def pawn_moves(context):
            calls.append(context)
            return context.moves_by_piece.get(chess.PAWN, ())

        @rule(moves=pawn_moves)
        def first(context, moves):
            batches.append(moves)
            yield Explanation(moves[0], "first", ())

        @rule(moves=pawn_moves)
        def second(context, moves):
            batches.append(moves)
            yield Explanation(moves[-1], "second", ())

        registry = tuple(group_rules([first, second]))
        self.assertEqual(registry, (When(pawn_moves, (first, second)),))
        board = chess.Board()
        result = rules.analyze(board, registry)
        self.assertEqual([m.rule for m in result.matches], ["first", "second"])
        self.assertIs(batches[0], batches[1])
        self.assertEqual(len(calls), 1)
        no_pawns = chess.Board("8/8/8/8/8/8/k7/2K5 w - - 0 1")
        self.assertFalse(rules.analyze(no_pawns, registry).matches)
        self.assertFalse(rules.analyze(no_pawns, [first]).matches)
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(batches), 2)

    def test_isolated_rule_obeys_its_gate(self):
        @rule(when=lambda context: context.board.is_check())
        def checked(context):
            yield Explanation(None, "in_check", ())

        self.assertFalse(rules.analyze(chess.Board(), [checked]).matches)
        with self.assertRaises(ValueError):
            rule(when=bool, moves=moves_by(chess.KING))

    def test_special_moves_keep_their_legal_semantics(self):
        board = chess.Board("r3k2r/1P6/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1")
        context = Context(board)
        captures = context.query(moves_by(chess.PAWN, capture=True))
        self.assertIn(board.parse_uci("e5d6"), captures)
        self.assertFalse(context.query(moves_by(chess.PAWN, target=chess.PAWN)))
        promotions = context.query(moves_by(chess.PAWN, target=chess.ROOK))
        self.assertEqual(len(promotions), 4)
        checks = context.query(moves_by(chess.PAWN, from_mask=chess.BB_B7, to_mask=chess.BB_A8, check=True))
        self.assertEqual({m.promotion for m in checks}, {chess.QUEEN, chess.ROOK})
        self.assertIn(board.parse_uci("e1g1"), context.query(moves_by(chess.KING, capture=False)))

    def test_captures_on_landing_are_reusable(self):
        board = chess.Board()
        board.push_san("e4")
        board.push_san("d5")
        context = Context(board)
        capture = board.parse_san("exd5")
        replies = context.captures_on_landing(capture)
        self.assertIs(replies, context.captures_on_landing(capture))
        self.assertEqual(replies, (chess.Move.from_uci("d8d5"),))
