"""Pawn support, queen lines and bishop routes against the outside passer."""

import chess

from dataloader import replay
from rules.geometry import line_san
from tests.queue_case import QueueCase


class FlankExchanges(QueueCase):
    def witness(self, ply, candidate, name, line, control):
        board = replay(f"master-00032:{ply}")
        analysis = self.assertFeature(board, candidate, name, control)
        self.assertIn(line, [line_san(board, moves) for item in analysis.matches
                             if item.rule == name and item.move.uci() == candidate for moves in item.lines])
        return board

    def test_slav_preemptive_pawn_exchange_needs_the_knight(self):
        name = "edge_double_push_preempts_pawn_support_with_knight_recapture"
        board = self.witness(8, "a2a4", name, "a4 b5 axb5 cxb5 Nxb5", {chess.C3: None, chess.B1: "N"})
        self.assertFeature(board, "a2a4", name, {chess.C6: None, chess.C7: "p"})
        self.assertFeature(board.mirror(), "a7a5", name)

    def test_bishop_chooses_a_square_which_meets_the_knight_retreat(self):
        self.witness(17, "g4f5", "chased_bishop_can_take_knight_attacking_other_bishop",
                     "Bf5 Nd3 Bxd3", {chess.B4: None})
        self.assertFeature(replay("master-00032:26"), "e5d3",
                           "central_knight_joins_queen_against_bishop_attacking_partner",
                           {chess.B3: None, chess.D1: "Q"})

    def test_counterattack_on_bishop(self):
        name = "edge_pawn_counterattacks_bishop_with_safe_reply"
        self.witness(49, "h7h6", name, "h6 gxf5 hxg5", {chess.G5: None, chess.F4: "B"})

    def test_blocking_the_passer_with_tempo(self):
        self.witness(88, "c6b5", "bishop_attacks_rook_while_covering_passer",
                     "Bb5 a4 Bxc4", {chess.C4: None, chess.B4: "r"})
        self.witness(92, "d2b4", "attacked_bishop_evades_to_stop_outside_passer",
                     "Bb4 a3 Bxa3", {chess.A4: None, chess.A5: "p"})

    def test_second_bishop_denies_a_followup_rook_attack(self):
        name = "bishop_retreat_allows_another_rook_chase"
        board = self.witness(94, "b4d6", name, "Bd6 Rb6", {chess.B2: None, chess.C2: "r"})
        board.set_piece_at(chess.F3, board.remove_piece_at(chess.E2))
        self.assertFeature(board, "b4c5", name, {chess.F3: None, chess.E2: "B"})

    def test_interposition_can_leave_both_bishops_under_attack(self):
        name = "rook_attacks_second_bishop_in_line_with_passer"
        board = self.witness(80, "f2e1", name, "Be1 R8d5", {chess.B5: None, chess.C6: "B"})
        self.assertFeature(board.mirror(), "f7e8", name)
