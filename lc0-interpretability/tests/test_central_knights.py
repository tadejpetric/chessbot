import chess

from dataloader import replay
from tests.queue_case import QueueCase


class CentralKnights(QueueCase):
    def test_defend_attacked_pawn_by_developing(self):
        board = replay("master-00006:3")
        feature = "developing_knight_saves_center_pawn"
        self.assertFeature(board, "b8c6", feature, {chess.F3: None, chess.G1: "N"})
        self.assertFeature(board.mirror(), "b1c3", feature, {chess.F6: None, chess.G8: "n"})

    def test_challenge_and_exchange(self):
        self.assertQueueLine("master-00006:16", [
            ("b1c3", "b1c3", "developing_knight_challenges_outpost",
             {chess.E4: None, chess.F6: "n"}),
            (None, "e4c3", "knight_exchange_doubles_pawns",
             {chess.C4: None, chess.A4: "P"}),
        ])
