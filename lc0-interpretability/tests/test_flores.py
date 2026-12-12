import chess

from dataloader import replay
from tests.queue_case import QueueCase


class FloresTests(QueueCase):
    def test_defense_of_both_center_pawns(self):
        board = replay("master-00012:6")
        feature = "knight_saves_center_pawn_preserving_queen_defense_of_neighbor"
        analysis = self.assertFeature(board, "b1c3", feature, {chess.F6: None, chess.G8: "n"})
        self.assertFeature(board.mirror(), "b8c6", feature)
        self.assertNotIn(board.parse_san("Nbd2"), [m.move for m in analysis.matches if m.rule == feature])

    def test_queen_prepares_bishop_exchange_and_long_castling(self):
        self.assertFeature(replay("master-00012:14"), "d1d2",
                           "queen_clears_long_castling_behind_bishop_against_fianchetto",
                           {chess.E3: None, chess.C1: "B"})

    def test_two_knights_and_rook_backed_edge_pawn(self):
        board = replay("master-00012:23")
        feature = "rook_backed_a_pawn_chases_knight"
        analysis = self.assertFeature(board, "a5a4", feature, {chess.B3: None, chess.D4: "N"})
        self.assertFeature(board, "a5a4", feature, {chess.A8: None, chess.B8: "r"})
        line = next(m.lines[0] for m in analysis.matches if m.rule == feature)
        self.assertEqual([m.uci() for m in line], ["a5a4", "c3a4", "a8a4"])

    def test_bishop_takes_in_center_and_rook_replaces_it(self):
        board = replay("master-00012:41")
        analysis = self.assertFeature(board, "c4d5", "bishop_takes_center_pawn_with_rook_replacement",
                                      {chess.A5: None, chess.A8: "r"})
        line = next(m.lines[0] for m in analysis.matches if m.rule == "bishop_takes_center_pawn_with_rook_replacement")
        self.assertEqual([m.uci() for m in line], ["c4d5", "c3d5", "a5d5"])

    def test_knight_clears_rook_entry_and_rook_clears_queen_ray(self):
        board = replay("master-00012:67")
        feature = "knight_check_clears_rook_entry_to_unmask_queen_capture"
        attack = self.assertFeature(board, "e2d4", feature, {chess.E5: None, chess.E6: "r"})
        lines = next(m.lines for m in attack.matches if m.rule == feature)
        board.push_uci("e2d4")
        board.push_uci("d1d4")
        discovery = "rook_check_unmasks_queen_capture"
        result = self.assertFeature(board, "e5e2", discovery, {chess.C7: None, chess.C6: "Q"})
        proof_lines = next(m.lines for m in result.matches if m.rule == discovery)
        self.assertEqual(tuple(line[2:] for line in lines), proof_lines)
        board.push_uci("e5e2")
        self.assertEqual({reply for _, reply, _ in proof_lines}, set(board.legal_moves))
        self.assertEqual({capture.uci() for _, _, capture in proof_lines}, {"f4c7"})

    def test_king_move_opens_own_rook_cover(self):
        board = replay("master-00012:52")
        self.assertNotIn(chess.D1, board.attackers(chess.WHITE, chess.B1))
        self.assertFeature(board, "c1b1", "king_evades_to_rook_and_pawn_cover",
                           {chess.D1: None, chess.D3: "R"})
        board.push_uci("c1b1")
        self.assertIn(chess.D1, board.attackers(chess.WHITE, chess.B1))

    def test_clear_escape_for_king(self):
        board = replay("master-00012:64")
        feature = "pawn_clears_king_escape_under_queen_and_knight_cover"
        analysis = self.assertFeature(board, "c2c4", feature, {chess.C7: None, chess.D7: "Q"})
        line = next(m.lines[0] for m in analysis.matches if m.rule == feature)
        self.assertEqual(line[-1].to_square, chess.C2)
        board.push(line[0])
        self.assertTrue(board.gives_check(line[1]))
