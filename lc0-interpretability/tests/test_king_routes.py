"""King moves must distinguish the two back ranks even in long endgames."""

import unittest

import chess

from rules import analyze


class KingShelterTests(unittest.TestCase):
    def shelter_moves(self, board):
        return {match.move for match in analyze(board).matches if match.rule == "king_returns_behind_g_pawn"}

    def test_capture_benchmark_game_27(self):
        # The white king can step from g7 onto the opposing back rank.
        board = chess.Board("2k5/6K1/8/8/8/4r1p1/8/8 w - - 6 92")
        for position, move in ((board, "g7g8"), (board.mirror(), "g2g1")):
            with self.subTest(move=move):
                self.assertIn(chess.Move.from_uci(move), position.legal_moves)
                self.assertFalse(self.shelter_moves(position))

    def test_only_a_return_from_the_second_rank_behind_a_friendly_pawn(self):
        board = chess.Board("k7/8/8/8/8/8/5KP1/8 w - - 0 1")
        self.assertEqual(self.shelter_moves(board), {board.parse_uci("f2g1")})
        other = board.mirror()
        self.assertEqual(self.shelter_moves(other), {other.parse_uci("f7g8")})
        board.remove_piece_at(chess.G2)
        self.assertFalse(self.shelter_moves(board))
        board = chess.Board("k7/8/8/8/8/8/6P1/5K2 w - - 0 1")
        self.assertFalse(self.shelter_moves(board))

    def test_a_pawn_on_the_home_side_cannot_shelter_a_king_on_the_far_rank(self):
        board = chess.Board("k7/5K2/8/8/8/8/6P1/8 w - - 0 1")
        for position in (board, board.mirror()):
            self.assertFalse(self.shelter_moves(position))
