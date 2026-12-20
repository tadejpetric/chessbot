"""Coordinating the center break and minor-piece development."""

import chess

from dataloader import replay
from rules.geometry import line_san
from tests.queue_case import QueueCase


class GabrielsenTests(QueueCase):
    def test_follow_the_accepted_c_pawn_with_a_break(self):
        board = replay("master-00026:5")
        feature = "accept_c_pawn_with_knight_restraining_center_and_c_pawn_break"
        analysis = self.assertFeature(board, "d5c4", feature, {chess.F6: None, chess.G8: "n"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "dxc4 e3 c5 Bxc4 cxd4")
        self.assertFeature(board, "d5c4", feature, {chess.B1: None, chess.D2: "N"})
        self.assertFeature(board.mirror(), "d4c5", feature)

    def test_fianchetto_keeps_answers_to_check_and_capture(self):
        board = replay("master-00026:6")
        feature = "prepare_fianchetto_with_queen_check_and_bishop_interposition"
        analysis = self.assertFeature(board, "g2g3", feature, {chess.F8: None, chess.E7: "b"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines}, {"g3 Bb4+ Bd2", "g3 dxc4 Qa4+"})
        self.assertFeature(board, "g2g3", feature, {chess.C7: None, chess.C6: "p"})
        self.assertFeature(board.mirror(), "g7g6", feature)

    def test_knight_can_join_the_bishop_or_already_be_there(self):
        board = replay("master-00026:8")
        feature = "bishop_develops_with_knight_route_to_double_pressure_on_c_pawn"
        self.assertFeature(board, "c1f4", feature, {chess.C3: None, chess.A4: "N"})
        board.set_piece_at(chess.B5, board.remove_piece_at(chess.C3))
        self.assertFeature(board, "c1f4", feature)

    def test_bishop_challenge_depends_on_its_own_chain(self):
        board = replay("master-00003:17")
        self.assertFeature(board, "c8a6", "bishop_develops_on_flank_to_offer_exchange",
                           {chess.D5: None, chess.C5: "p"})
        board = replay("master-00026:10")
        self.assertFeature(board, "b2b3", "flank_pawn_opens_bishop_and_backs_exchange",
                           {chess.B7: None, chess.B6: "p"})

    def test_develop_the_bishop_before_the_undefended_knight(self):
        board = replay("master-00026:17")
        feature = "bishop_prepares_knight_development_against_central_knight"
        analysis = self.assertFeature(board, "c8b7", feature, {chess.E5: None, chess.F3: "N"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines},
                         {"Bb7 O-O Nc6 Nxc6 Bxc6", "Nc6 Nxc6"})
        self.assertFeature(board.mirror(), "c1b2", feature)
        board.set_piece_at(chess.F3, board.remove_piece_at(chess.E5))
        self.assertFeature(board, "b8c6", "knight_develops_to_join_pawn_attack_on_center",
                           {chess.F3: None, chess.E5: "N"})
