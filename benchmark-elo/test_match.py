import random
import unittest

from match import SIMPLE, chess, performance, simple
from calibrate import fit


class BenchmarkTests(unittest.TestCase):
    def test_move_selection(self):
        board = chess.Board()
        for san in ("e4", "d5", "exd5", "Qxd5", "Nc3", "Qe4+"):
            board.push_san(san)
        before = board.copy()
        for name in SIMPLE:
            move = simple(name, board, random.Random(42))
            self.assertIn(move, board.legal_moves)
            self.assertEqual(board, before)
            self.assertEqual(board.move_stack, before.move_stack)
            if name in ("greedy", "material-1"):
                self.assertEqual(move.uci(), "c3e4")

    def test_fit(self):
        ratings = fit(["weak", "1100", "strong"], [
            ("weak", "1100", 0, 0, 4), ("weak", "strong", 0, 0, 4),
            ("1100", "strong", 0, 0, 4)])
        self.assertEqual(ratings["1100"], 1100)
        self.assertLess(ratings["weak"], 1100)
        self.assertGreater(ratings["strong"], 1100)

    def test_performance(self):
        self.assertAlmostEqual(performance([700, 1100], 1), 900)
        self.assertAlmostEqual(performance([700] * 11, 10), 1100)
        self.assertIsNone(performance([700], 0))
        self.assertIsNone(performance([700], 1))


if __name__ == "__main__":
    unittest.main()
