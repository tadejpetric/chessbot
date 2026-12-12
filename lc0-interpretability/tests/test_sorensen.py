import chess

from dataloader import replay
from tests.queue_case import QueueCase


class SorensenTests(QueueCase):
    def test_open_bishop_recapture(self):
        board = replay("master-00008:8")
        feature = "short_push_opens_bishop_recapture_on_flank"
        analysis = self.assertFeature(board, "e2e3", feature, {chess.C6: None, chess.C7: "p"})
        witness = next(match.lines[0] for match in analysis.matches if match.rule == feature)
        self.assertEqual([m.uci() for m in witness], ["e2e3", "d5c4", "f1c4"])

    def test_supported_expansion_with_tempo(self):
        board = replay("master-00008:13")
        feature = "supported_flank_push_chases_bishop"
        self.assertFeature(board, "b7b5", feature, {chess.C6: None, chess.C7: "p"})
        self.assertFeature(board.mirror(), "b2b4", feature)

    def test_attack_and_defend_the_loose_knight(self):
        self.assertQueueLine("master-00008:27", [
            ("d8d5", "d8d5", "queen_centralizes_attacking_loose_knight",
             {chess.F2: None, chess.F3: "P"}),
            (None, "f2f3", "pawn_defends_loose_knight_from_queen",
             {chess.D5: None, chess.D8: "q"}),
        ])
