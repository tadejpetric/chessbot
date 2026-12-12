import chess

from dataloader import replay
from tests.queue_case import QueueCase


class GrubertTests(QueueCase):
    def test_pawn_chases_bishop(self):
        self.assertFeature(replay("master-00006:20"), "c4c5", "doubled_pawn_chases_bishop",
                           {chess.D6: None, chess.E7: "b"})
        self.assertFeature(replay("master-00006:20"), "c4c5", "doubled_pawn_chases_bishop",
                           {chess.B7: None, chess.B6: "p"})

    def test_pin_and_checking_clearance(self):
        unpin = {chess.G4: None, chess.C8: "b"}
        self.assertQueueLine("master-00006:27", [
            ("c6d4", "c6d4", "knight_takes_pawn_under_relative_pin", unpin),
            (None, "d3h7", "checking_bishop_clears_queen_capture", unpin),
        ])
        board = replay("master-00006:28")
        feature = "checking_bishop_clears_queen_capture"
        analysis = self.assertFeature(board, "d3h7", feature, {chess.D4: None, chess.C6: "n"})
        lines = [line for match in analysis.matches if match.rule == feature for line in match.lines]
        self.assertIn(tuple(map(chess.Move.from_uci, ("d3h7", "g8h7", "d1d4"))), lines)
        self.assertFeature(board.mirror(), "d6h2", feature)

    def test_queen_checks_instead_of_immediate_pawn_recapture(self):
        self.assertFeature(replay("master-00006:32"), "d4d3", "queen_checks_and_attacks_loose_bishop",
                           {chess.H7: None, chess.G8: "k"})

    def test_rook_uses_blockaded_pawn_as_support(self):
        self.assertFeature(replay("master-00006:42"), "c1c6",
                           "rook_attacks_queen_blockading_supporting_pawn",
                           {chess.D5: None, chess.D4: "P"})

    def test_queen_check_with_rook_followup(self):
        board = replay("master-00006:46")
        feature = "queen_check_enables_rook_check_on_shelter"
        analysis = self.assertFeature(board, "f3h3", feature, {chess.C6: None, chess.C5: "R"})
        lines = [line for match in analysis.matches if match.rule == feature for line in match.lines]
        self.assertIn(tuple(map(chess.Move.from_uci, ("f3h3", "h7g8", "c6g6"))), lines)
