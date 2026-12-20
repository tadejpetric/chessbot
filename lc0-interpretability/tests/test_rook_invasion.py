"""Defending a rook beside the king and a knight's second jump."""

import chess

from dataloader import replay
from rules import analyze
from rules.geometry import line_san
from tests.queue_case import QueueCase


class RookInvasionTests(QueueCase):
    def test_defender_and_second_attacker(self):
        board = replay("master-00025:46")
        self.assertFeature(board, "c2f2", "queen_backs_invading_rook_against_king_capture",
                           {chess.D8: None, chess.E8: "q"})
        board.push_san("Qf2")
        self.assertFeature(board, "d8e8", "queen_joins_king_against_queen_defended_rook",
                           {chess.G8: None, chess.H8: "k"})

    def test_cash_in_the_rook_before_removing_the_knight(self):
        board = replay("master-00025:48")
        feature = "queen_covers_knight_jump_with_rook_intermezzo_before_capture"
        analysis = self.assertFeature(board, "f2f4", feature, {chess.C6: None, chess.B8: "n"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        lines = {line_san(board, line) for line in witness.lines}
        self.assertIn("Qf4 Nxe5 Qxe5 Kxf7", lines)
        self.assertIn("Qf4 Nxe5 Rxh7 Kxh7 Qxe5", lines)
        self.assertIn("Qf4 Nxe5 Rg7+ Kxg7 Qxe5+", lines)
        self.assertFeature(board.mirror(), "f7f5", feature)

        # The same entry works from a different knight square, even
        # without either pawn. The rook can still check before Qxe5.
        board.set_piece_at(chess.C4, board.remove_piece_at(chess.C6))
        board.remove_piece_at(chess.E5)
        board.remove_piece_at(chess.H7)
        analysis = self.assertFeature(board, "f2f4", feature)
        witness, = [e for e in analysis.matches if e.rule == feature and e.move == board.parse_san("Qf4")]
        self.assertIn("Qf4 Ne5 Rg7+ Kxg7 Qxe5+", {line_san(board, line) for line in witness.lines})

    def test_evade_while_covering_the_next_knight_fork(self):
        board = replay("master-00025:49")
        self.assertFeature(board, "c6e5", "knight_wins_pawn_chasing_bishop_with_queen_rook_fork_in_reach",
                           {chess.F2: None, chess.F4: "Q"})
        board.push_san("Nxe5")
        guard = "bishop_escapes_knight_and_can_take_it_on_queen_rook_fork"
        evidence = self.assertFeature(board, "d3e2", guard, {chess.H2: None, chess.H3: "P"})
        witness, = [e for e in evidence.matches if e.rule == guard]
        self.assertEqual(line_san(board, witness.lines[0]), "Be2 Nxg4 Bxg4")
        board.remove_piece_at(chess.G4)
        evidence = self.assertFeature(board, "d3e2", guard)
        witness, = [e for e in evidence.matches if e.rule == guard]
        self.assertEqual(line_san(board, witness.lines[0]), "Be2 Ng4 Bxg4")

    def test_queen_prepares_replacing_rook_on_the_file(self):
        self.assertFeature(replay("master-00025:51"), "d8e7",
                           "queen_attacks_forward_rook_and_clears_rook_challenge_with_recapture",
                           {chess.F2: None, chess.C2: "Q"})
        self.assertFeature(replay("master-00025:53"), "e5f7",
                           "knight_blocks_rook_entry_and_covers_supporting_pawn_push",
                           {chess.H7: None, chess.H6: "p"})

    def test_rook_must_leave_the_queen_in_front(self):
        feature = "rook_backs_queen_beside_enemy_king"
        self.assertFeature(replay("master-00007:50"), "d1f1", feature)
        self.assertFalse(any(m.rule == feature for m in analyze(replay("master-00025:48")).matches))

    def test_need_for_new_flight_depends_on_enemy_bishop(self):
        feature = "h_pawn_creates_flight_with_queen_answer_to_capture"
        self.assertFeature(replay("master-00015:64"), "h2h3", feature, {chess.C6: None, chess.D7: "b"})
