"""Current-position edits preserve the supplied history for T1 probes."""

import unittest

import chess

from experiment import edit_pieces
from network import encode
from policy_probe import changes


class ProbeTests(unittest.TestCase):
    def test_move_the_last_double_pushed_pawn(self):
        board = chess.Board()
        for san in ("e4", "e6", "e5", "d5"):
            board.push_san(san)
        planes = encode(board, repeat_fen=True)
        for edit in ("d5d7", "d5d6", "d5"):
            donor, altered = edit_pieces(board, planes, changes(board, edit))
            self.assertIsNone(donor.ep_square)
            self.assertFalse(donor.has_legal_en_passant())
            self.assertTrue((altered[:, 12:] == planes[:, 12:]).all())
            self.assertTrue((altered[:, :12] == encode(donor)[:, :12]).all())
        donor, _ = edit_pieces(board, planes, changes(board, "a2a3"))
        self.assertTrue(donor.has_legal_en_passant())
        self.assertTrue(board.has_legal_en_passant())
        self.assertEqual(len(board.move_stack), 4)

    def test_reject_other_invalid_edits(self):
        board = chess.Board()
        board.push_san("e4")
        with self.assertRaises(ValueError):
            edit_pieces(board, encode(board), changes(board, "e4,e1"))
