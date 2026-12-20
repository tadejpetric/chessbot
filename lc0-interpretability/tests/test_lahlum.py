"""Pressure on the advanced chain and the timing of the central recapture."""

import chess

from dataloader import replay
from rules.geometry import line_san
from tests.queue_case import QueueCase


class LahlumTests(QueueCase):
    def test_build_pressure_before_exchanging_the_c_pawn(self):
        self.assertFeature(replay("master-00025:7"), "d8b6", "queen_backs_c_pawn_break_attacking_b_pawn",
                           {chess.C5: None, chess.C4: "p"})
        board = replay("master-00025:10")
        self.assertFeature(board, "a2a3", "a_pawn_prepares_b_pawn_against_queen_backed_break",
                           {chess.B6: None, chess.D8: "q"})
        self.assertFeature(board.mirror(), "a7a6", "a_pawn_prepares_b_pawn_against_queen_backed_break")

    def test_route_to_f5_and_bishop_response(self):
        board = replay("master-00025:11")
        feature = "edge_knight_route_to_double_pressure_on_chain_base"
        analysis = self.assertFeature(board, "g8h6", feature, {chess.C6: None, chess.B8: "n"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Nh6 Bxh6 gxh6")
        self.assertFeature(board, "g8h6", feature, {chess.G7: None, chess.G6: "p"})
        board.push_san("Nh6")
        self.assertFeature(board, "f1d3", "bishop_develops_contesting_edge_knight_entry",
                           {chess.H6: None, chess.G8: "n"})
        self.assertFeature(replay("master-00025:16"), "c1b2",
                           "bishop_defends_chain_base_from_vacated_b_pawn_square",
                           {chess.F5: None, chess.H6: "n"})

    def test_chase_before_recapturing_depends_on_both_knights(self):
        board = replay("master-00025:14")
        feature = "chase_guard_and_trade_other_knight_before_pawn_recovery"
        analysis = self.assertFeature(board, "b4b5", feature, {chess.H6: None, chess.G8: "n"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertIn("b5 Na5 Bxh6 gxh6 cxd4", {line_san(board, line) for line in witness.lines})
        self.assertFeature(board, "b4b5", feature, {chess.C6: None, chess.B8: "n"})
        self.assertFeature(board, "b4b5", feature, {chess.B6: None, chess.D8: "q"})
        self.assertFeature(board, "b4b5", feature, {chess.C1: None, chess.E3: "B"})
        self.assertFeature(board.mirror(), "b5b4", feature)
