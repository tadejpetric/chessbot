import chess

from dataloader import replay
from tests.queue_case import QueueCase


class MoenTests(QueueCase):
    def test_queen_joins_pin_and_rook_reinforces(self):
        self.assertQueueLine("master-00009:25", [
            ("d8f6", "d8f6", "queen_attacks_knight_pinned_to_queen", {chess.G4: None, chess.C8: "b"}),
            ("d3c2", "e1e3", "rook_guards_doubly_attacked_pinned_knight", {chess.F6: None, chess.D8: "q"}),
            (None, "g4f3", "bishop_takes_knight_inviting_queen_trade", {chess.F6: None, chess.D8: "q"}),
        ])

    def test_queen_replaces_doubling_pawn_capture(self):
        self.assertFeature(replay("master-00009:23"), "d8d6", "queen_takes_bishop_instead_of_doubling_pawns",
                           {chess.D5: None, chess.E5: "p"})

    def test_pawn_endgame_en_passant_exchange(self):
        board = replay("master-00009:54")
        feature = "double_push_offers_ep_with_edge_recapture"
        analysis = self.assertFeature(board, "b2b4", feature, {chess.C4: None, chess.C5: "p"})
        witness = next(m.lines[0] for m in analysis.matches if m.rule == feature)
        board.push(witness[0])
        self.assertTrue(board.is_en_passant(witness[1]))

    def test_king_control_discourages_break(self):
        board = replay("master-00009:54")
        board.set_piece_at(chess.G6, board.remove_piece_at(chess.F5))
        self.assertFeature(board, "f3f4", "doubled_pawn_breaks_against_neighbor",
                           {chess.G6: None, chess.F5: "k"})
