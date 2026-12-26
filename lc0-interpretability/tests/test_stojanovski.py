"""Center breaks, long diagonal exchanges and move order in the English."""

import chess

from dataloader import replay
from tests.queue_case import QueueCase


def position(ply):
    return replay(f"master-00035:{ply}")


class ContestedCenter(QueueCase):
    def test_knight_recovers_the_break_and_bishop_joins_the_attack(self):
        name = "d_pawn_break_with_queen_backed_knight_against_fianchetto"
        self.assertWitness(position(5), "d7d5", name, "d5 cxd5 Nxd5", {chess.F6: None, chess.G8: "n"})
        self.assertFeature(position(5).mirror(), "d2d4", name)
        self.assertFeature(position(8), "f1g2", "fianchetto_joins_knight_to_overload_defense_of_central_knight",
                           {chess.C3: None, chess.B1: "N"})
        self.assertChoices([("master-00035:5", (), "d5"),
                            ("master-00035:5", [(chess.F6, chess.G8)], "Nc6"),
                            ("master-00035:8", (), "Bg2")])

    def test_retreat_depends_on_both_pawn_recaptures(self):
        name = "central_knight_retreat_covers_rook_instead_of_trading_on_double_pawn_cover"
        lines = self.assertWitness(position(9), "d5c7", name, "Nxc3 bxc3", {chess.B2: None, chess.B3: "P"})
        self.assertIn("Nxc3 dxc3", lines)
        self.assertFeature(position(9), "d5c7", name, {chess.D2: None, chess.D3: "P"})
        # The same two attacks need no escape when the c-pawn backs the knight.
        self.assertFeature(position(9), "d5c7", name, {chess.C5: None, chess.C6: "p"})
        self.assertChoices([("master-00035:9", (), "Nc7"),
                            ("master-00035:9", [(chess.B2, chess.B3)], "Nxc3")])

    def test_development_changes_the_cost_of_a_double_push(self):
        name = "short_d_pawn_push_avoids_losing_pawn_to_c_file_capture"
        self.assertWitness(position(10), "d2d3", name, "d4 cxd4", {chess.C5: None, chess.C6: "p"})
        self.assertWitness(position(11), "b8c6", "knight_covers_center_push_and_contests_other_central_file",
                           "e5 Nxe5", {chess.F3: None, chess.G1: "N"})
        self.assertWitness(position(12), "d2d3", name, "d4 cxd4", {chess.C6: None, chess.B8: "n"})
        self.assertChoices([("master-00035:10", (), "d3"),
                            ("master-00035:11", (), "Nc6"),
                            ("master-00035:11", [(chess.F3, chess.G1)], "e5"),
                            ("master-00035:12", (), "d3"),
                            ("master-00035:12", [(chess.C6, chess.B8)], "d4")])

    def test_unpin_and_meet_the_break_with_a_check(self):
        self.assertFeature(position(13), "c8d7", "bishop_unpins_knight_with_discovered_attack_on_pinning_queen",
                           {chess.A4: None, chess.D1: "Q"})
        name = "queen_meets_center_push_with_knight_trade_and_check"
        self.assertWitness(position(14), "a4e4", name, "Qe4 e5 Nxe5 Nxe5 Qxe5+", {chess.E7: None, chess.E6: "p"})
        self.assertFeature(position(14).mirror(), "a5e5", name)
        self.assertChoices([("master-00035:13", (), "Bd7"),
                            ("master-00035:13", [(chess.A4, chess.D1)], "e5"),
                            ("master-00035:14", (), "Qe4")])

    def test_chase_the_queen_before_allowing_the_knight_entry(self):
        self.assertWitness(position(15), "f7f5", "pawn_chases_queen_supporting_contested_knight_entry",
                           "f5 Ne5 fxe4", {chess.F3: None, chess.G1: "N"})
        name = "knight_attacks_bishop_with_queen_fork_after_exchange"
        self.assertWitness(position(16), "f3e5", name, "Ne5 Nxe5 Qxe5", {chess.G6: None, chess.G7: "p"})
        self.assertFeature(position(16), "f3e5", name, {chess.E4: None, chess.A4: "Q"})
        self.assertChoices([("master-00035:15", (), "f5"),
                            ("master-00035:15", [(chess.F3, chess.G1)], "g6"),
                            ("master-00035:16", (), "Ne5"),
                            ("master-00035:16", [(chess.G6, chess.G7)], "d4")])

    def test_pawn_can_take_the_checking_queen(self):
        board = position(18)
        name = "knight_takes_bishop_instead_of_trading_on_pawn_guarded_square"
        self.assertWitness(board, "e5d7", name, "Nxc6 Bxc6 Qxc6+ bxc6", {chess.B7: None, chess.B6: "p"})
        board.set_piece_at(chess.B6, board.remove_piece_at(chess.B7))
        self.assertWitness(board, "e5c6", "knight_exchange_permits_safe_queen_check_if_bishop_recaptures",
                           "Nxc6 Bxc6 Qxc6+", {chess.B6: None, chess.B7: "p"})
        self.assertChoices([("master-00035:18", (), "Nxd7"),
                            ("master-00035:18", [(chess.B7, chess.B6)], "Nxc6")])


class DiagonalAndFile(QueueCase):
    def test_defend_the_bishops_target_instead_of_trading_the_other_bishop(self):
        self.assertWitness(position(25), "c7e6", "knight_covers_loose_pawn_against_bishop_and_contests_center",
                           "Ne6 Bxc5 Nxc5", {chess.E3: None, chess.C1: "B"})
        name = "fianchetto_exchange_allows_inward_recapture_without_doubled_pawns"
        self.assertWitness(position(25), "g7c3", name, "Bxc3 bxc3", {chess.B2: None, chess.B3: "P"})
        self.assertFeature(position(25), "g7c3", name, {chess.D3: None, chess.C4: "P"})
        self.assertChoices([("master-00035:25", (), "Ne6"),
                            ("master-00035:25", [(chess.E3, chess.C1)], "Rfd8"),
                            ("master-00035:25", [(chess.B2, chess.B3)], "Bxc3")])

    def test_queen_unblocks_the_bishop_and_targets_an_edge_pawn(self):
        name = "queen_uncovers_bishop_on_knight_screening_queen_and_guarding_pawn"
        self.assertFeature(position(26), "e4a4", name, {chess.D7: None, chess.D6: "q"})
        self.assertFeature(position(26), "e4a4", name, {chess.G2: None, chess.F1: "B"})
        self.assertWitness(position(29), "b7b6", "pawn_defends_bishop_target_and_opens_queen_cover_of_edge_pawn",
                           "b6 Qxa7 Qxa7", {chess.E3: None, chess.C1: "B"})
        self.assertChoices([("master-00035:26", (), "Qa4"),
                            ("master-00035:26", [(chess.E6, chess.C7)], "Bxc5"),
                            ("master-00035:29", (), "b6")])

    def test_keep_one_rook_behind_the_knight(self):
        self.assertWitness(position(27), "f8d8", "rook_backs_queen_leaving_other_rook_to_cover_screening_knight",
                           "Rfd8 Bxc6 Rxc6", {chess.C8: None, chess.A8: "r"})
        self.assertWitness(position(28), "a1c1", "corner_rook_joins_opposing_rook_file_behind_bishop_target",
                           "Rac1 Bxc3 Rxc3", {chess.C3: None, chess.E4: "N"})
        self.assertWitness(position(28), "g2c6", "fianchetto_exchange_activates_opposing_rook_on_knight_file",
                           "Bxc6 Rxc6", {chess.C8: None, chess.A8: "r"})
        self.assertChoices([("master-00035:27", (), "Rfd8"),
                            ("master-00035:28", (), "Rac1"),
                            ("master-00035:28", [(chess.C8, chess.A8)], "Bxc6")])

    def test_rook_answers_the_intermediate_knight_check(self):
        name = "rook_covers_pawn_against_knight_check_during_queen_trade"
        self.assertWitness(position(30), "f1e1", name, "Rfe1 Ncd4 Qxd7 Nxe2+ Rxe2 Rxd7",
                           {chess.D8: None, chess.F8: "r"})
        self.assertFeature(position(30), "f1e1", name, {chess.C1: None, chess.B1: "R"})
        self.assertChoices([("master-00035:30", (), "Rfe1")])

    def test_knight_recapture_depends_on_rook_behind_queen(self):
        exchange = "Nxd4 Qxd7 Rxd7"
        self.assertWitness(position(31), "e6d4", "other_knight_enters_center_leaving_queen_screen_to_recapture",
                           "Ned4 Bxd4 " + exchange, {chess.D7: None, chess.D6: "q"})
        self.assertWitness(position(32), "e3d4", "bishop_takes_central_knight_drawing_screen_off_queen_diagonal",
                           "Bxd4 " + exchange, {chess.A4: None, chess.E4: "Q"})
        name = "knight_takes_bishop_uncovering_rook_backed_queen_trade"
        self.assertWitness(position(33), "c6d4", name, exchange, {chess.D8: None, chess.F8: "r"})
        self.assertFeature(position(33).mirror(), "c3d5", name)
        self.assertChoices([("master-00035:31", (), "Ned4"),
                            ("master-00035:32", (), "Bxd4"),
                            ("master-00035:33", (), "Nxd4"),
                            ("master-00035:33", [(chess.D8, chess.F8)], "Bxd4"),
                            ("master-00035:33", [(chess.A4, chess.E4)], "cxd4")])

    def test_trade_queens_before_chasing_the_knight(self):
        name = "trade_queens_before_pawn_chase_allows_knight_fork"
        lines = self.assertWitness(position(34), "a4d7", name, "Qxd7 Rxd7 e3 Ne2+ Nxe2",
                                   {chess.C1: None, chess.A1: "R"})
        self.assertIn("e3 Ne2+ Nxe2 Qxa4", lines)
        self.assertChoices([("master-00035:34", (), "Qxd7"),
                            ("master-00035:34", [(chess.B6, chess.B7)], "Qxa7")])

    def test_knight_escape_clears_a_second_attack_on_the_file(self):
        name = "center_break_and_knight_escape_open_rook_file_for_bishop"
        lines = self.assertWitness(position(38), "d3d4", name, "d4 cxd4 Nb5 d3 Rxc6 Rxc6 Bxc6",
                                   {chess.C1: None, chess.A1: "R"})
        self.assertIn("d4 cxd4 Ne2 d3 Rxc6 Rxc6 Bxc6", lines)
        self.assertFeature(position(38), "d3d4", name, {chess.E3: None, chess.E2: "P"})
        self.assertFeature(position(38).mirror(), "d6d5", name)
        self.assertChoices([("master-00035:38", (), "d4"),
                            ("master-00035:38", [(chess.C8, chess.A8)], "Bxc6")])

    def test_king_walk_when_the_bishop_recapture_no_longer_attacks_a_rook(self):
        board = position(38)
        self.assertWitness(board, "d3d4", "bishop_finishes_file_exchange_with_tempo_on_second_rook",
                           "d4 cxd4 Nb5 d3 Rxc6 Rxc6 Bxc6", {chess.D7: None, chess.D8: "r"})
        name = "king_approaches_rook_target_before_knight_joins_attack"
        board.set_piece_at(chess.D8, board.remove_piece_at(chess.D7))
        lines = self.assertWitness(board, "g1f1", name, "Kf1 Nb4 Ke2 Rxd3 Rxd3 Nxd3 Kxd3",
                                   {chess.E3: None, chess.E2: "P"})
        self.assertIn("Kf1 Ne5 Ke2 Rxd3 Rxd3 Nxd3 Kxd3", lines)
        self.assertWitness(board.mirror(), "g8f8", name, "Kf8 Nb5 Ke7 Rxd6 Rxd6 Nxd6 Kxd6")
        self.assertChoices([("master-00035:38", [(chess.D7, chess.D8)], "Kf1")])
