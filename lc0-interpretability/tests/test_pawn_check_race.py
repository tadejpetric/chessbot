"""Look through a counterattack on the defender of a chasing pawn."""

import chess

from dataloader import replay
from rules.geometry import line_san
from tests.queue_case import QueueCase


class PawnCheckRaceTests(QueueCase):
    feature = "king_keeps_multiple_retreats_when_pawn_check_answers_counterattack"

    def test_check_precedes_escape_from_the_fork(self):
        board = replay("master-00025:35")
        evidence = self.assertFeature(board, "g7g8", self.feature, {chess.F3: None, chess.D2: "N"})
        witness, = [e for e in evidence.matches if e.rule == self.feature]
        lines = {line_san(board, line) for line in witness.lines}
        self.assertIn("e5 g5 e4 gxf6+ Rxf6 Bxe4", lines)
        self.assertIn("Kg8 g5 Bh8", lines)
        self.assertIn("Kg8 g5 Bg7", lines)
        self.assertFeature(board, "g7g8", self.feature, {chess.H7: None, chess.H6: "p"})
        self.assertFeature(board, "g7g8", self.feature, {chess.G6: None})
        self.assertFeature(board.mirror(), "g2g1", self.feature)

    def test_second_target_is_optional(self):
        board = replay("master-00025:35")
        board.set_piece_at(chess.E2, board.remove_piece_at(chess.D3))
        evidence = self.assertFeature(board, "g7g8", self.feature)
        witness, = [e for e in evidence.matches if e.rule == self.feature]
        self.assertIn("e5 g5 e4 gxf6+ Rxf6", {line_san(board, line) for line in witness.lines})

    def test_same_relation_on_other_files(self):
        board = chess.Board("4r3/5kp1/3pbp2/8/5P2/2B1N3/8/K7 b - - 0 1")
        evidence = self.assertFeature(board, "f7f8", self.feature)
        witness, = [e for e in evidence.matches if e.rule == self.feature and e.move.uci() == "f7f8"]
        self.assertIn("d5 f5 d4 fxe6+ Rxe6 Bxd4", {line_san(board, line) for line in witness.lines})
