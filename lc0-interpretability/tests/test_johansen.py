import chess

from dataloader import replay
from tests.queue_case import QueueCase


class JohansenTests(QueueCase):
    def test_restrain_pair(self):
        board = replay("master-00007:5")
        feature = "fianchetto_restrains_center_pair"
        self.assertFeature(board, "d7d6", feature, {chess.E4: None, chess.E3: "P"})
        self.assertFeature(board.mirror(), "d2d3", feature)

    def test_knight_already_guards_other_center_pawn(self):
        self.assertFeature(replay("master-00007:6"), "c1e3", "bishop_develops_to_reinforce_center_pair",
                           {chess.C3: None, chess.B1: "N"})

    def test_check_down_long_diagonal(self):
        feature = "bishop_takes_knight_with_check_doubling_pawns"
        for ply in (9, 11):
            with self.subTest(ply=ply):
                board = replay(f"master-00007:{ply}")
                self.assertFeature(board, "g7c3", feature, {chess.F4: None, chess.D2: "P"})

    def test_queen_race_for_loose_pawn(self):
        self.assertQueueLine("master-00007:20", [
            ("g1f3", "d1d2", "queen_steps_up_to_guard_f_pawn", {chess.D6: None, chess.D8: "q"}),
            (None, "d6f4", "queen_takes_loose_f_pawn_before_castling", {chess.C3: None, chess.D2: "B"}),
        ])

    def test_rook_lift_tracks_queen_rank(self):
        for ply, entry in [(24, chess.B5), (32, chess.B3)]:
            board = replay(f"master-00007:{ply}")
            feature = "rook_prepares_lift_against_queen"
            analysis = self.assertFeature(board, "a1b1", feature, {chess.B2: "P"})
            self.assertTrue(any(("entry", entry) in m.bindings for m in analysis.matches if m.rule == feature))

    def test_trade_draws_queen_away_from_center(self):
        self.assertFeature(replay("master-00007:42"), "c4f7", "bishop_deflects_queen_from_center",
                           {chess.C7: None, chess.D7: "q"})

    def test_rook_behind_queen_makes_the_recapture_mate(self):
        board = replay("master-00007:56")
        feature = "bishop_lures_rook_into_queen_mate"
        analysis = self.assertFeature(board, "e7f8", feature, {chess.F1: None, chess.D1: "R"})
        witness = next(match.lines[0] for match in analysis.matches if match.rule == feature)
        self.assertEqual(board.variation_san(witness), "29. Bf8 Rxf8 30. Qxf8#")

    def test_countercheck_under_mate_threat(self):
        self.assertFeature(replay("master-00007:57"), "a6f1",
                           "queen_takes_rook_with_check_under_mate_threat",
                           {chess.F8: None, chess.E7: "B"})
