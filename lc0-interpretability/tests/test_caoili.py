"""Queen lines in the Kan Sicilian and a fork before a pin."""

import chess

from dataloader import replay
from rules.geometry import line_san
from tests.queue_case import QueueCase


class CaoiliTests(QueueCase):
    def test_a_pawn_covers_both_knight_jumps(self):
        board = replay("master-00023:9")
        feature = "queen_uses_half_open_c_file_with_a_pawn_stopping_knight_tempo"
        analysis = self.assertFeature(board, "d8c7", feature, {chess.A6: None, chess.A7: "p"})
        self.assertEqual({line_san(board, line) for match in analysis.matches
                          if match.rule == feature for line in match.lines},
                         {"Qc7 Ndb5 axb5", "Qc7 Ncb5 axb5"})

    def test_bishop_screen_and_queen_defense(self):
        self.assertQueueLine("master-00023:12", [
            ("c1e3", "d4f3", "knight_escapes_queen_when_bishop_screens_own_queen",
             {chess.D3: None, chess.E2: "B"}),
            ("f8c5", "f8c5", "queen_backed_bishop_develops_against_bishop_guarded_knight",
             {chess.B6: None, chess.D8: "q"}),
            (None, "d3e2", "bishop_steps_aside_to_restore_queen_defense_of_knight",
             {chess.D1: None, chess.B1: "Q"}),
        ])

    def test_fork_and_pin_across_five_roots(self):
        moves = ("c5d4", "e2d4", "g4f2", "f1f2", "b6d4")
        features = ("chased_bishop_trades_to_clear_pinning_queen_capture",
                    "knight_removes_bishop_before_fork_and_pin_exchange",
                    "win_center_knight_while_saving_forking_knight",
                    "rook_safely_takes_knight_forking_queen_and_bishop",
                    "queen_takes_center_knight_pinning_rook_to_king")
        board = replay("master-00023:21")
        for index, (candidate, feature) in enumerate(zip(moves, features, strict=True)):
            with self.subTest(ply=board.ply()):
                control = {chess.D1: None, chess.E1: "Q"} if index < 3 else None
                analysis = self.assertFeature(board, candidate, feature, control)
                if index < 3:
                    self.assertIn(moves[index:], [tuple(m.uci() for m in line) for match in analysis.matches
                                                  if match.rule == feature for line in match.lines])
            board.push_uci(candidate)
        self.assertTrue(board.is_pinned(chess.WHITE, chess.F2))

    def test_attacker_and_defender_change_the_order_of_captures(self):
        feature = "win_center_knight_while_saving_forking_knight"
        for edits, expected in (
            ({}, "g4f2"),
            ({"d1": None, "h1": "Q"}, "e5d4"),
            ({"e2": "P"}, "e5d4"),
            ({"d7": None, "d6": "p"}, "e5d4"),
            ({"d7": None, "d6": "p", "c8": None, "b7": "b"}, "g4f2"),
        ):
            with self.subTest(edits=edits):
                board = replay("master-00023:23")
                for name, symbol in edits.items():
                    board.set_piece_at(chess.parse_square(name), chess.Piece.from_symbol(symbol) if symbol else None)
                self.assertTrue(board.is_valid())
                analysis = self.assertFeature(board, expected, feature)
                self.assertEqual({e.move.uci() for e in analysis.matches if e.rule == feature}, {expected})
