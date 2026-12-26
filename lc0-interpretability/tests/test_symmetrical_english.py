"""Both sides' plans around a contested b-file advance."""

import chess

from dataloader import replay
from rules.geometry import line_san
from tests.queue_case import QueueCase


class EnglishTests(QueueCase):
    def test_rook_joins_a_pawn_in_preparing_the_break(self):
        board = replay("master-00030:10")
        support = "rook_backs_a_pawn_after_b_file_exchange"
        self.assertFeature(board, "a1b1", support, {chess.C5: None, chess.C7: "p"})
        self.assertFeature(board, "a1b1", support, {chess.A3: None, chess.A2: "P"})
        self.assertFeature(board.mirror(), "a8b8", support)
        board.push_san("Rb1")
        pressure = "keep_bishop_on_knight_during_opposing_b_pawn_break"
        self.assertFeature(board, "e7e6", pressure, {chess.G7: None, chess.F8: "b"})
        self.assertFeature(board, "e7e6", pressure, {chess.A7: None, chess.A5: "p"})

    def test_queen_loses_access_to_the_pawn(self):
        board = replay("master-00030:19")
        feature = "rook_backed_edge_pawn_fixes_flank_and_controls_b_file_entry"
        analysis = self.assertFeature(board, "a5a4", feature, {chess.C2: None, chess.E1: "N"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "a4 Nxa4 Rxa4")
        self.assertFeature(board.mirror(), "a4a5", feature)

    def test_knight_retreat_supports_opposite_break(self):
        board = replay("master-00030:21")
        feature = "knight_routes_to_cover_rook_backed_b_pawn_break"
        self.assertFeature(board, "f6e8", feature, {chess.B8: None, chess.A8: "r"})
        board.push_san("Ne8")
        self.assertFeature(board, "c1d2", "bishop_backs_knight_in_front_of_b_file_break",
                           {chess.A3: None, chess.A2: "P"})
