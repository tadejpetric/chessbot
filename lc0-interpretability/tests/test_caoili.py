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

    def test_bishop_clearance_and_seventh_rank_entry(self):
        board = replay("master-00023:36")
        feature = "bishop_clears_rook_exchange_and_targets_pawn"
        analysis = self.assertFeature(board, "a5b4", feature, {chess.D6: None, chess.D7: "p"})
        self.assertEqual([line_san(board, line) for match in analysis.matches
                          if match.rule == feature for line in match.lines],
                         ["Bb4 axb5 Rxa8 Qxa8 Bxd6"])
        self.assertQueueLine("master-00023:40", [
            ("c4c7", "c4c7", "bishop_backed_rook_hits_queen_and_joins_attack_on_f_pawn",
             {chess.A5: None, chess.D2: "B"}),
            ("b7a6", "b7a6", "queen_counterattacks_bishop_backing_rook_and_guards_flank_pawn",
             {chess.B5: None, chess.B4: "p"}),
            ("a5d2", "a5d2", "bishop_escapes_queen_to_back_queen_beside_open_f_file",
             {chess.G5: None, chess.H4: "Q"}),
            (None, "a6b6", "queen_attacks_one_rook_and_pins_other_on_f_file",
             {chess.C7: None, chess.E7: "R"}),
        ])

    def test_recapture_diagonal_and_queen_interposition(self):
        for ply in (52, 56):
            self.assertFeature(replay(f"master-00023:{ply}"), "f2f6",
                               "rook_takes_f_pawn_with_safe_diagonal_queen_recapture",
                               {chess.H4: None, chess.G3: "Q"})
        board = replay("master-00023:58")
        feature = "queen_blocks_check_offering_both_heavy_piece_trades"
        analysis = self.assertFeature(board, "h4f2", feature, {chess.F7: None, chess.E7: "r"})
        self.assertEqual([line_san(board, line) for match in analysis.matches
                          if match.rule == feature for line in match.lines],
                         ["Qf2 Qxf2+ Rxf2 Rxf2 Kxf2"])
        self.assertFeature(replay("master-00023:59"), "a7e7", "queen_pins_rook_to_queen_and_supports_rook_exchange",
                           {chess.H4: None, chess.H3: "Q"})
