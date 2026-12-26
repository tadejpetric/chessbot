"""Pawn breaks with deferred compensation, and stopping an outside passer."""

import chess

from dataloader import replay
from rules.geometry import exchange_on, line_san, play
from tests.queue_case import QueueCase


class LockedCenterTests(QueueCase):
    def lines(self, board, candidate, name, control=None):
        analysis = self.assertFeature(board, candidate, name, control)
        return {line_san(board, line) for e in analysis.matches
                if e.move.uci() == candidate and e.rule == name for line in e.lines}

    def test_rook_backs_recapture_after_f_pawn_advance(self):
        board = replay("master-00031:34")
        name = "rook_backs_flank_recapture_after_break_in_locked_center"
        self.assertFeature(board, "e1f1", name, {chess.G3: None, chess.G4: "P"})
        self.assertFeature(board.mirror(), "e8f8", name)
        for move in ("Rf1", "Rf8", "f4", "exf4", "gxf4"):
            board.push_san(move)
        self.assertIn(chess.F1, board.attackers(chess.WHITE, chess.F4))

    def test_pawn_loss_opens_rook_check_and_bishop_tempo(self):
        board = replay("master-00031:47")
        child = play(board, board.parse_san("c4"))
        self.assertEqual(exchange_on(child, chess.C4)[0], 1)
        check = "pawn_fork_opens_rook_check_after_capture"
        tempo = "pawn_fork_clears_bishop_attack_on_recapturing_knight"
        self.assertEqual(self.lines(board, "c5c4", check, {chess.D8: None, chess.F8: "r"}),
                         {"c4 dxc4 Rd2+"})
        self.assertEqual(self.lines(board, "c5c4", tempo, {chess.B5: None, chess.B7: "p"}),
                         {"c4 dxc4 bxc4 Nxc4 Bb5"})
        self.assertFeature(board.mirror(), "c4c5", tempo)

    def test_bishop_switches_diagonals_then_blocks_and_defends(self):
        prep = "bishop_attacks_outside_passer_with_route_to_seventh"
        stop = "bishop_can_take_edge_passer_on_seventh"
        defend = "bishop_blocks_edge_passer_and_backs_king_target"
        board = replay("master-00031:125")
        self.assertIn("Bf7 h6 Bg8", self.lines(board, "c4f7", prep, {chess.H5: None, chess.H4: "P"}))
        board.push_san("Be6")
        board.push_san("h6")
        self.assertEqual(self.lines(board, "e6g8", stop, {chess.H6: None, chess.H5: "P"}), {"Bg8 h7 Bxh7"})
        self.assertFeature(board.mirror(), "e3g1", stop)
        board.push_san("Bg8")
        board.push_san("Ke3")
        self.assertFeature(board, "g8h7", defend, {chess.E4: None, chess.E5: "p"})

    def test_check_past_the_local_exchange(self):
        board = replay("master-00031:44")
        name = "local_exchange_opens_compensating_capture_with_check"
        self.assertIn("f4 exf4 gxf4 Qxf4+ Qxf4 Nxf4 Rxg7+",
                      self.lines(board, "f2f4", name, {chess.G1: None, chess.E1: "R"}))
        self.assertFeature(board.mirror(), "f7f5", name)

    def test_bishop_retreat_guards_knight_entry(self):
        board = replay("master-00031:101")
        name = "bishop_escapes_while_covering_knight_attack_on_partner"
        self.assertIn("Ba6 Nc4 Bxc4",
                      self.lines(board, "e2a6", name, {chess.D6: None, chess.F8: "b"}))

    def test_queen_occupies_the_knights_fork_square(self):
        board = replay("master-00031:39")
        feature = "knight_can_attack_new_bishop_guard_and_center_pawn"
        self.assertIn("Bf6 Ng4 Be7 Nxe5",
                      self.lines(board, "e7f6", feature, {chess.H5: None, chess.G4: "Q"}))
