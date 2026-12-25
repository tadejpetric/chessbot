"""Pawn moves that change development and the safety of a recapture."""

import chess

from dataloader import replay
from rules.geometry import line_san
from tests.queue_case import QueueCase


class ThorhallssonTests(QueueCase):
    def test_prepare_the_contested_center_push_before_knight_development(self):
        board = replay("master-00027:3")
        feature = "c_pawn_prepares_contested_d_pawn_advance_before_knight_development"
        analysis = self.assertFeature(board, "c7c6", feature, {chess.C4: None, chess.C2: "P"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "c6 e3 d5 cxd5 cxd5")
        self.assertFeature(board, "c7c6", feature, {chess.C8: None})
        self.assertFeature(board, "c7c6", feature, {chess.B1: None, chess.C3: "N"})
        self.assertFeature(board, "c7c6", feature, {chess.G1: None, chess.F3: "N"})
        self.assertFeature(board.mirror(), "c2c3", feature)

    def test_avoid_a_rim_jump_the_pawn_can_meet_with_tempo(self):
        feature = "flank_knight_threatens_undefended_pawn"
        board = replay("master-00027:6")
        board.set_piece_at(chess.B4, chess.Piece.from_symbol("P"))
        self.assertFeature(board, "b1a3", feature, {chess.B4: None})

    def test_keep_bishop_recapture_without_losing_the_center_pawn(self):
        board = replay("master-00027:8")
        feature = "short_push_frees_bishop_avoiding_loss_on_double_push"
        analysis = self.assertFeature(board, "e2e3", feature, {chess.F1: None})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines}, {"e3 axb5 Bxb5", "e4 Nxe4"})
        self.assertFeature(board, "e2e3", feature, {chess.F6: None, chess.G8: "n"})
        self.assertFeature(board, "e2e3", feature, {chess.F2: None, chess.F3: "P"})
        self.assertFeature(board.mirror(), "e7e6", feature)
        board.push_san("f3")
        self.assertFeature(board, "a6b5", "edge_pawn_wins_pawn_opening_rook_line_to_enemy_pawn",
                           {chess.F3: None, chess.F2: "P", chess.E2: None, chess.E3: "P"})
        board.push_san("axb5")
        feature = "double_push_links_flank_pawn_to_advanced_center_pawn"
        analysis = self.assertFeature(board, "e2e4", feature, {chess.F3: None, chess.F2: "P"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "e4 Nxe4 fxe4")

    def test_a_central_knight_route_can_replace_the_rim_jump(self):
        board = replay("master-00007:23")
        self.assertFeature(board, "g8h6", "knight_develops_around_f_pawn", {chess.E7: None})

    def test_supported_wing_pawn_takes_away_both_exits(self):
        feature = "supported_pawn_push_denies_both_third_rank_knight_exits"
        for ply in (11, 13, 15):
            board = replay(f"master-00027:{ply}")
            analysis = self.assertFeature(board, "b5b4", feature, {chess.B1: None})
            witness, = [e for e in analysis.matches if e.rule == feature]
            self.assertEqual({line_san(board, line) for line in witness.lines},
                             {"b4 Nc3 bxc3", "b4 Na3 bxa3"})
            self.assertFeature(board, "b5b4", feature, {chess.C5: None, chess.C6: "p"})

    def test_development_can_invite_a_pawn_chase_with_tempo(self):
        feature = "develop_knight_with_bishop_backed_queen_attack_after_chase"
        for ply in (14, 16):
            board = replay(f"master-00027:{ply}")
            analysis = self.assertFeature(board, "b1a3", feature, {chess.B6: None, chess.D8: "q"})
            witness, = [e for e in analysis.matches if e.rule == feature]
            self.assertEqual(line_san(board, witness.lines[0]), "Na3 b4 Nc4")
            self.assertFeature(board, "b1a3", feature, {chess.F1: None})
            self.assertFeature(board, "b1a3", feature, {chess.B5: None})
            self.assertFeature(board.mirror(), "b8a6", feature)

    def test_queen_escape_balances_both_pawns(self):
        feature = "queen_evades_knight_holding_wing_pawn_and_pressuring_center"
        board = replay("master-00027:19")
        self.assertFeature(board, "b6b7", feature, {chess.B8: None, chess.C6: "n"})
        self.assertFeature(board, "b6b7", feature, {chess.D5: None, chess.D4: "P"})
        self.assertFeature(board, "b6b7", feature, {chess.C5: None})
        self.assertFeature(board, "b6b7", feature, {chess.C4: None})

    def test_defender_reaches_the_end_of_the_pawn_exchange(self):
        board = replay("master-00027:22")
        feature = "knight_leaves_bishop_attack_to_save_center_pawn"
        analysis = self.assertFeature(board, "c4e3", feature, {chess.A6: None, chess.C8: "b"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Ne3 exd5 Nxd5 Nxd5 Qxd5")
        self.assertFeature(board, "c4e3", feature, {chess.E4: None, chess.B3: None})

    def test_either_heavy_piece_can_give_the_discovered_check(self):
        board = replay("master-00027:23")
        feature = "develop_bishop_to_screen_discovered_recapture_check"
        analysis = self.assertFeature(board, "f8e7", feature, {chess.E3: None, chess.B3: "Q"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines}, {"Be7", "exd5 exd5+"})
        board.set_piece_at(chess.E3, chess.Piece(chess.ROOK, chess.WHITE))
        self.assertFeature(board, "f8e7", feature, {chess.E3: "B"})
        self.assertFeature(board.mirror(), "f1e2", feature)

    def test_bishop_battery_meets_the_pawn_chase(self):
        board = replay("master-00027:25")
        feature = "develop_bishop_with_queen_behind_to_meet_knight_chase"
        analysis = self.assertFeature(board, "f8d6", feature, {chess.C7: None, chess.D8: "q"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Bd6 e5 Bxe5")
        self.assertFeature(board, "f8d6", feature, {chess.F6: None, chess.G8: "n"})

    def test_castling_rook_does_not_save_a_knight_from_a_pawn(self):
        feature = "castle_connects_rook_to_minor_on_half_open_f_file"
        board = replay("master-00027:29")
        board.set_piece_at(chess.E5, None)
        board.set_piece_at(chess.E4, chess.Piece(chess.PAWN, chess.WHITE))
        self.assertFeature(board, "e8g8", feature, {chess.E4: None, chess.E5: "P"})

    def test_exchange_can_give_the_pawn_back_with_check(self):
        board = replay("master-00027:32")
        feature = "queen_recapture_allows_recovery_of_center_pawn_with_check"
        analysis = self.assertFeature(board, "c4d5", feature, {chess.C6: None, chess.B8: "n"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Bxd5 exd5 Qxd5 Qxe5+ Qxe5 Nxe5")
        self.assertFeature(board, "c4d5", feature, {chess.C7: None, chess.B7: "q"})
        self.assertFeature(board, "c4d5", feature, {chess.E6: None})
