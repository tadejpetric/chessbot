"""Attacking or displacing a defender in the Sveshnikov and in rook endings."""

import chess

from dataloader import replay
from rules.geometry import line_san
from tests.queue_case import QueueCase


class DefenderTests(QueueCase):
    def test_pawn_fork_and_outpost_recapture(self):
        board = replay("master-00029:15")
        fork = "supported_double_push_threatens_two_knights"
        self.assertFeature(board, "b7b5", fork, {chess.A3: None, chess.B1: "N"})
        self.assertFeature(board.mirror(), "b2b4", fork, {chess.A3: None, chess.A2: "P"})
        board.push_san("b5")
        capture = "bishop_takes_outpost_guard_with_tempo_on_queen_recapture"
        self.assertFeature(board, "g5f6", capture, {chess.D6: None, chess.D7: "p"})
        board.push_san("Bxf6")
        recapture = "pawn_takes_bishop_avoiding_knight_tempo_on_queen"
        analysis = self.assertFeature(board, "g7f6", recapture, {chess.E5: None, chess.E6: "p"})
        match, = [e for e in analysis.matches if e.rule == recapture]
        self.assertEqual([line_san(board, line) for line in match.lines], ["gxf6 Nd5", "Qxf6 Nd5"])

    def test_cut_off_the_queen_then_unpin_the_bishop(self):
        cut = "interpose_to_win_pinned_piece_with_check"
        free = "king_unpins_slider_to_attack_blocker"
        self.assertQueueLine("master-00029:62", [
            ("c2d4", "c2d4", cut, {chess.G8: None, chess.H8: "k"}),
            (None, "g8h8", free, {chess.G4: None, chess.F4: "R"}),
        ])
        board = replay("master-00029:62")
        analysis = self.assertFeature(board, "c2d4", cut, {chess.G4: None, chess.F4: "R"})
        witness, = [e for e in analysis.matches if e.rule == cut]
        self.assertEqual(line_san(board, witness.lines[0]), "Nd4 Qxd4 Rxd4")
        self.assertFeature(board.mirror(), "c7d5", cut)

    def test_knight_support_and_rook_pin(self):
        board = replay("master-00029:77")
        feature = "knight_covers_second_pawn_while_defending_against_rook"
        self.assertFeature(board, "e5f7", feature, {chess.A6: None, chess.A7: "R"})
        board = replay("master-00029:86")
        self.assertFeature(board, "a7a6", "rook_pins_pawn_outside_knight_cover",
                           {chess.E5: None, chess.C4: "n"})

    def test_answer_to_knight_check_must_consider_a_second_fork(self):
        board = replay("master-00029:98")
        name = "king_allows_unanswered_knight_fork_of_rook"
        analysis = self.assertFeature(board, "e3d3", name, {chess.D1: None, chess.A1: "R"})
        lines = [line_san(board, line) for m in analysis.matches if m.rule == name for line in m.lines]
        self.assertIn("Kd3 Nf2+", lines)
        self.assertFalse(any(line.startswith("Kd2 ") for line in lines))
