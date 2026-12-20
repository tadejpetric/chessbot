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

    def test_file_exchange_depends_on_the_queens_second_attack(self):
        for ply in (54, 58):
            self.assertFeature(replay(f"master-00025:{ply}"), "f6f8",
                               "exchange_double_attacked_rook_with_check", {chess.E7: None, chess.D6: "q"})
        board = replay("master-00025:55")
        trade = "rook_trade_offers_queen_trade_or_pawn_chase"
        evidence = self.assertFeature(board, "f8f6", trade, {chess.E7: None, chess.D6: "q"})
        witness, = [e for e in evidence.matches if e.rule == trade]
        self.assertEqual({line_san(board, l) for l in witness.lines}, {"Rxf6 gxf6", "Rxf6 Qxf6 Qxf6 gxf6"})
        board.push_san("Nf7")
        self.assertFeature(board, "h2h4", "pawn_defends_rook_support_against_knight",
                           {chess.F7: None, chess.D6: "n"})

    def test_recapture_abandons_a_mating_square(self):
        board = replay("master-00025:60")
        feature = "taking_piece_back_allows_mate"
        analysis = self.assertFeature(board, "g4d7", feature, {chess.G5: None})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Bxd7 Qxd7 Rxf8+ Kg7 Qf6#")
        self.assertIsNone(witness.strength)
        self.assertFeature(board.mirror(), "g5d2", feature)
        # Another flight square breaks the line, as does a second recapture.
        self.assertFeature(board, "g4d7", feature, {chess.H7: None, chess.H6: "p"})
        self.assertFeature(board, "g4d7", feature, {chess.C7: "r"})
        board.push_san("Bxd7")
        self.assertTrue(board.is_legal(chess.Move.from_uci("f8f6")))

    def test_trade_with_check_before_collecting_the_knight(self):
        board = replay("master-00025:63")
        feature = "checking_queen_trade_preserves_piece_win"
        analysis = self.assertFeature(board, "f8f2", feature, {chess.D6: None, chess.B5: "n"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Qxf2+ Kxf2 exd4")
        self.assertFeature(board.mirror(), "f1f7", feature)
