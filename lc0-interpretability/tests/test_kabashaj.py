import chess

from dataloader import replay
from tests.queue_case import QueueCase


class KabashajTests(QueueCase):
    def test_d_pawn_evades_c_pawn_from_either_side(self):
        feature = "queen_backed_d_pawn_evades_c_pawn"
        self.assertFeature(replay("master-00014:4"), "d4d5", feature, {chess.C5: None, chess.C6: "p"})
        self.assertFeature(replay("master-00014:11"), "d5d4", feature, {chess.C4: None, chess.C3: "P"})

    def test_both_knights_can_fork_king_and_rook(self):
        feature = "minor_piece_covers_king_rook_fork_including_second_knight"
        self.assertFeature(replay("master-00014:18"), "b1a3", feature, {chess.B4: None, chess.D5: "n"})
        board = replay("master-00014:24")
        defense = self.assertFeature(board, "f3d1", feature, {chess.B4: None, chess.D4: None})
        lines = next(m.lines for m in defense.matches if m.rule == feature)
        self.assertEqual({tuple(m.uci() for m in line) for line in lines}, {
            ("f3d1", "b4c2", "a3c2", "d4c2", "d1c2"),
            ("f3d1", "d4c2", "a3c2", "b4c2", "d1c2"),
        })
        self.assertFeature(board.mirror(), "f6d8", feature)

    def test_bishop_trade_frees_knight_to_attack_passer(self):
        feature = "bishop_trade_frees_knight_escape_attacking_recapturing_pawn"
        attack = self.assertFeature(replay("master-00014:30"), "e3d4", feature, {chess.A3: None, chess.B1: "N"})
        self.assertEqual([m.uci() for m in next(x for x in attack.matches if x.rule == feature).lines[0]],
                         ["e3d4", "e5d4", "a3b5"])

    def test_rook_switch_targets_pawn_on_seventh(self):
        feature = "rook_switches_files_to_join_seventh_rank_attack"
        for ply in (47, 49):
            with self.subTest(ply=ply):
                self.assertFeature(replay(f"master-00014:{ply}"), "c6f6", feature,
                                   {chess.E2: None, chess.E8: "r"})

    def test_rook_trade_clears_promotion_with_knight_recapture(self):
        board = replay("master-00014:77")
        feature = "rook_trade_draws_blockader_off_knight_backed_promotion"
        control = {chess.B2: None, chess.C4: "n"}
        attack = self.assertFeature(board, "h2h1", feature, control)
        line, = next(m.lines for m in attack.matches if m.rule == feature)
        self.assertEqual([m.uci() for m in line], ["h2h1", "d1h1", "d2d1q", "h1d1", "b2d1"])
        self.assertFeature(board.mirror(), "h7h8", feature)
        self.assertFeature(replay("master-00014:79"), "d2d1q",
                           "queen_promotion_with_knight_recapture_against_rook", control)
