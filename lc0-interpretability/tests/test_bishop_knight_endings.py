"""Attacking loose pawns and preparing king activity in minor endings."""

import chess

from dataloader import replay
from rules.geometry import line_san
from tests.queue_case import QueueCase


class BishopKnightTests(QueueCase):
    def test_loose_pawn_fork_and_removing_a_defender(self):
        board = replay("master-00025:69")
        feature = "safe_knight_forks_unguarded_pawns"
        analysis = self.assertFeature(board, "d6b5", feature, {chess.A3: None, chess.A2: "P"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({sq for _, sq in witness.bindings}, {chess.A3, chess.D4})
        self.assertFeature(board.mirror(), "d3b4", feature)
        board.push_san("Nb5")
        self.assertFeature(board, "e6d5", "bishop_removes_blocker_to_create_passed_pawn", {chess.C6: "p"})
        board.push_san("Bxd5")
        self.assertFeature(board, "b5a3", "knight_takes_base_of_pawn_chain",
                           {chess.B4: None, chess.B3: "P"})

    def test_cover_both_knight_forks_before_the_king_steps_up(self):
        board = replay("master-00025:72")
        feature = "bishop_covers_knight_forks_before_king_entry"
        analysis = self.assertFeature(board, "d5e4", feature, {chess.H4: None})
        witness, = [e for e in analysis.matches if e.rule == feature]
        lines = {line_san(board, line) for line in witness.lines}
        self.assertTrue({"Be4 Nc2 Bxc2", "Be4 Nf5 Bxf5"} <= lines)
        self.assertTrue(any(l.startswith("Ke3 Nc2+ ") and l.endswith(" Nxa3") for l in lines))
        self.assertTrue(any(l.startswith("Ke3 Nf5+ ") and l.endswith(" Nxh4") for l in lines))
        self.assertFeature(board, "d5e4", feature, {chess.B4: None, chess.B3: "P"})
        self.assertFeature(board.mirror(), "d4e5", feature)
        # With one target on each side, the two checks are still dangerous.
        board.remove_piece_at(chess.B4)
        self.assertFeature(board, "d5e4", feature, {chess.A3: None})

    def test_king_and_bishop_alternately_chase_the_knight(self):
        board = replay("master-00025:75")
        self.assertFeature(board, "d4b5", "knight_escapes_king_with_loose_pawn_target",
                           {chess.A3: None, chess.A4: "P"})
        board.push_san("Ne6")
        self.assertFeature(board, "e4d5", "bishop_offers_trade_of_king_defended_knight",
                           {chess.E7: None, chess.D6: "k"})
        board.push_san("Bd5")
        self.assertFeature(board, "e6g7", "knight_evades_bishop_with_route_to_pawn_threat",
                           {chess.D5: None, chess.E4: "B"})

    def test_the_knights_second_jump_after_the_pawn_break(self):
        board = replay("master-00025:78")
        feature = "king_backs_break_and_can_take_knight_pursuing_pawn"
        analysis = self.assertFeature(board, "e3f4", feature, {chess.H4: None, chess.H3: "P"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Kf4 Nf5 h5 Ng3 Kxg3")
        self.assertFeature(board.mirror(), "e6f5", feature)
        board.push_san("Be4")
        feature = "king_covers_knight_check_against_central_entry"
        analysis = self.assertFeature(board, "e7e6", feature, {chess.E4: None, chess.F3: "B"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Ke6 Kd4 Nf5+ Bxf5+ Kxf5")

    def test_check_and_evade_under_king_cover(self):
        self.assertQueueLine("master-00025:81", (
            ("g7e6", "g7e6", "knight_checks_from_king_cover_and_attacks_pawn", {chess.D6: None, chess.C7: "k"}),
            (None, "f4g4", "king_guards_pawn_under_knight_check", {chess.G5: None}),
        ))
