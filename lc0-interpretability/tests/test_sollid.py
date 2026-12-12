import chess

from dataloader import replay
from tests.queue_case import QueueCase


class SollidTests(QueueCase):
    def test_bishop_pressure_on_sole_defender_and_response(self):
        board = replay("master-00011:4")
        attack = "bishop_develops_against_sole_knight_defender"
        self.assertFeature(board, "f1b5", attack, {chess.C6: None, chess.B8: "n"})
        self.assertFeature(board, "f1b5", attack, {chess.D7: None, chess.D6: "p"})
        self.assertFeature(board.mirror(), "f8b4", attack)
        board.push_uci("f1b5")
        self.assertFeature(board, "a7a6", "edge_pawn_chases_bishop_attacking_sole_knight_defender",
                           {chess.F3: None, chess.G1: "N"})

    def test_reuse_diagonal_after_f_pawn_disappears(self):
        self.assertFeature(replay("master-00011:12"), "b5c4",
                           "bishop_controls_castling_square_on_open_diagonal", {chess.F7: "p"})
        self.assertFeature(replay("master-00011:20"), "b5c4",
                           "bishop_backs_knight_on_exposed_castling_diagonal",
                           {chess.D5: None, chess.C3: "N"})

    def test_pawn_pinned_to_queen(self):
        feature = "pawn_challenges_center_pawn_pinned_to_queen_by_bishop"
        board = replay("master-00011:34")
        self.assertFeature(board, "c3c4", feature, {chess.C6: None, chess.B6: "q"})
        self.assertFeature(replay("master-00011:35"), "e5e4",
                           "center_pawn_chases_bishop_pinning_pawn_to_queen",
                           {chess.F3: None, chess.D3: "B"})

    def test_spare_rook_on_each_side(self):
        feature = "rook_backs_central_piece_preserving_other_rooks_knight_guard"
        self.assertFeature(replay("master-00011:37"), "a8e8", feature,
                           {chess.F5: None, chess.D4: "n"})
        self.assertFeature(replay("master-00011:40"), "f1e1", feature,
                           {chess.D2: None, chess.B3: "N"})

    def test_bishop_skewer_needs_queen_cover_and_rook_target(self):
        board = replay("master-00011:42")
        feature = "queen_backed_bishop_skewers_queen_and_rook"
        self.assertFeature(board, "g4h5", feature, {chess.E8: None, chess.D8: "r"})
        self.assertFeature(board, "g4h5", feature, {chess.E2: None, chess.E3: "Q"})

    def test_mate_on_pinned_shelter_pawn_and_defense(self):
        board = replay("master-00011:49")
        control = {chess.H5: None, chess.F5: "r"}
        self.assertFeature(board, "g6g3", "queen_enters_pinned_pawn_attack_threatening_mate", control)
        board.push_uci("g6g3")
        self.assertFalse(board.is_legal(chess.Move.from_uci("h2g3")))
        feature = "queen_returns_beside_king_to_stop_mate_on_shelter"
        analysis = self.assertFeature(board, "e3g1", feature, control)
        line = next(m.lines[0] for m in analysis.matches if m.rule == feature)
        self.assertEqual([m.uci() for m in line], ["e3g1", "g3h2", "g1h2"])
        board.push(chess.Move.null())
        board.push_uci("g3h2")
        self.assertTrue(board.is_checkmate())
