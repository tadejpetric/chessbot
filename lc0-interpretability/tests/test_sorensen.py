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

    def test_defend_bishop_under_rook_attack(self):
        self.assertFeature(replay("master-00008:40"), "a4a5", "pawn_defends_loose_bishop_from_rook",
                           {chess.B6: None, chess.C7: "B"})

    def test_passers_and_rook_choice(self):
        board = replay("master-00008:50")
        feature = "rook_steps_onto_loose_passer_file"
        analysis = self.assertFeature(board, "a1b1", feature, {chess.B4: None, chess.D4: "p"})
        self.assertNotIn(board.parse_uci("c1b1"), [m.move for m in analysis.matches if m.rule == feature])

    def test_blockade_requires_passer(self):
        self.assertFeature(replay("master-00008:55"), "b7c6", "bishop_blocks_opposing_passer",
                           {chess.D7: "p"})

    def test_front_rook_can_offer_trade(self):
        board = replay("master-00008:60")
        self.assertFeature(board, "c3c2", "front_rook_challenges_invading_rook",
                           {chess.C1: None, chess.B1: "R"})

    def test_knight_reinforces_passer_with_two_recapture_options(self):
        feature = "knight_covers_pawn_with_recapture"
        for ply, recapture, control in [(72, "c3d3", {chess.C3: None, chess.C2: "R"}),
                                         (78, "d2d3", {chess.D2: None, chess.E1: "K"})]:
            with self.subTest(ply=ply):
                board = replay(f"master-00008:{ply}")
                analysis = self.assertFeature(board, "b2d3", feature, control)
                lines = [line for match in analysis.matches if match.rule == feature for line in match.lines]
                self.assertIn(tuple(map(chess.Move.from_uci, ["b2d3", "b5d3", recapture])), lines)
