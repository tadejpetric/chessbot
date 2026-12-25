"""Common activity signals and concrete alternatives in the open center."""

import chess

from dataloader import replay
from predictor import Features
from rules import analyze
from rules.activity import mobility
from rules.geometry import line_san, play
from tests.queue_case import QueueCase


class ActivityTests(QueueCase):
    def test_check_moves_king_or_permits_interposition(self):
        board = replay("master-00027:61")
        features = Features.from_analysis(analyze(board))
        first = features.moves[board.parse_san("Qe3+").uci()]
        second = features.moves[board.parse_san("Qc1+").uci()]
        self.assertEqual(first["check_reply_count"], .3)
        self.assertEqual(second["check_reply_count"], .3)
        self.assertIn("check_requires_king_move", first)
        self.assertNotIn("check_requires_king_move", second)
        self.assertNotIn("check_requires_king_move", features.position)
        self.assertNotIn("moves_queen", features.position)
        board.push_san("Qc1+")
        board.push_san("Ne1")

    def test_mobility_excludes_own_units_and_enemy_pawn_control(self):
        board = chess.Board("6k1/8/8/2p5/4N3/2P5/8/5K2 w - - 0 1")
        # c3 is occupied and d6 is currently available.
        self.assertEqual(mobility(board, chess.E4, chess.WHITE), 7)
        board.set_piece_at(chess.E7, chess.Piece.from_symbol("p"))
        self.assertEqual(mobility(board, chess.E4, chess.WHITE), 5)
        self.assertEqual(mobility(board.mirror(), chess.E5, chess.BLACK), 5)

    def test_piece_activity_does_not_reward_a_losing_entry(self):
        board = chess.Board("6k1/8/2p5/8/8/8/8/3R2K1 w - - 0 1")
        move = board.parse_san("Rd5")
        features = Features.from_analysis(analyze(board)).moves[move.uci()]
        self.assertIn("piece_under_pawn_attack", features)
        self.assertIn("allows_losing_exchange", features)
        self.assertNotIn("change_in_piece_mobility", features)
        board.remove_piece_at(chess.C6)
        self.assertNotIn("allows_losing_exchange", Features.from_analysis(analyze(board)).moves[move.uci()])

    def test_check_both_adds_target_and_changes_mobility(self):
        board = replay("master-00027:73")
        move = board.parse_san("Qc4+")
        self.assertFeature(board, move.uci(), "check_adds_target",
                           {chess.D4: None, chess.F3: "N", chess.E4: None, chess.B7: "Q"})
        # With the queen still on e4, moving the knight opens Qxc4.
        self.assertFeature(board, move.uci(), "change_in_piece_mobility", {chess.D4: None, chess.F3: "N"})
        child = play(board, move)
        delta = mobility(child, move.to_square, board.turn) - mobility(board, move.from_square, board.turn)
        self.assertEqual(delta, 4)
        terms = Features.from_analysis(analyze(board)).moves[move.uci()]
        self.assertEqual(terms["change_in_piece_mobility"], delta / 10)

    def test_center_pair_without_pawn_recapture(self):
        board = replay("master-00018:5")
        feature = "flank_pawn_splits_unbacked_center_pair"
        self.assertFeature(board, "c5d4", feature, {chess.E4: None, chess.E3: "P"})
        self.assertFeature(board, "c5d4", feature, {chess.C2: None, chess.C3: "P"})
        self.assertFeature(board.mirror(), "c4d5", feature)

    def test_knight_recapture_has_an_answer_to_development_with_tempo(self):
        feature = "knight_takes_instead_of_exposing_queen_to_development"
        for locator in ("master-00012:8", "master-00018:6"):
            board = replay(locator)
            analysis = self.assertFeature(board, "f3d4", feature, {chess.B8: None})
            witness, = [x for x in analysis.matches if x.rule == feature]
            self.assertEqual([line_san(board, line) for line in witness.lines],
                             ["Nxd4 Nc6 Nxc6", "Qxd4 Nc6"])
            self.assertFeature(board.mirror(), "f6d5", feature)
        self.assertFeature(replay("master-00012:8"), "f3d4", feature, {chess.C3: None, chess.B1: "N"})
