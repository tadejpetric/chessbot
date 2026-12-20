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

    def test_attack_on_knight_switches_from_pawn_break_to_trade(self):
        board = replay("master-00025:17")
        push = "f_pawn_break_while_two_knights_pressure_chain_base"
        self.assertFeature(board, "f7f6", push, {chess.F1: None, chess.D3: "B"})
        self.assertFeature(board, "f7f6", push, {chess.G4: "P"})
        board.set_piece_at(chess.D3, board.remove_piece_at(chess.F1))
        trade = "attacked_knight_trades_bishop_with_tempo_on_queen"
        analysis = self.assertFeature(board, "f5e3", trade, {chess.D1: None, chess.A4: "Q"})
        witness, = [e for e in analysis.matches if e.rule == trade]
        self.assertEqual(line_san(board, witness.lines[0]), "Nxe3 fxe3")

    def test_development_on_the_open_c_file(self):
        knight = "knight_develops_toward_queen_chase_and_pawn_backed_outpost"
        for ply in (18, 24, 26):
            self.assertFeature(replay(f"master-00025:{ply}"), "b1c3", knight, {chess.B6: None, chess.C7: "q"})
        bishop = "bishop_guards_pawn_chain_clearing_open_c_file_for_rook"
        self.assertFeature(replay("master-00025:23"), "c8d7", bishop, {chess.A8: None, chess.B8: "r"})
        self.assertFeature(replay("master-00025:27"), "c8d7", bishop, {chess.E6: None, chess.E5: "p"})

    def test_bishop_recapture_against_knight_defended_pawn(self):
        board = replay("master-00025:25")
        feature = "bishop_capture_adds_pressure_on_knight_defended_center_with_rook_behind"
        self.assertFeature(board, "e7f6", feature, {chess.F3: None, chess.G5: "N"})
        self.assertFeature(board.mirror(), "e2f3", feature)

    def test_open_file_behind_queen_and_closed_central_file(self):
        board = replay("master-00025:34")
        feature = "corner_rook_joins_queen_on_open_c_file_preserving_knight_guard"
        self.assertFeature(board, "a1c1", feature, {chess.C2: None, chess.B2: "Q"})
        board.remove_piece_at(chess.D4)
        self.assertFeature(board, "a1d1", "rook_backs_central_piece_preserving_other_rooks_knight_guard",
                           {chess.D4: "P"})

    def test_central_knight_uncovers_attack_if_bishop_loses_king_cover(self):
        board = replay("master-00025:36")
        feature = "central_knight_uncovers_rook_against_bishop_with_pawn_recapture"
        analysis = self.assertFeature(board, "f3e5", feature, {chess.H8: None, chess.G7: "k"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Ne5 Bxe5 dxe5")

    def test_rook_recapture_keeps_the_file(self):
        board = replay("master-00025:42")
        feature = "rook_recaptures_checking_rook_on_open_file"
        analysis = self.assertFeature(board, "a1f1", feature, {chess.F3: "P"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines}, {"Rxf1", "Bxf1", "Kxf1"})
