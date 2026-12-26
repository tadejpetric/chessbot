"""Pawn chases, counterattacks and recurring back-rank tactics."""

import chess

from dataloader import replay
from tests.queue_case import QueueCase


def position(ply):
    return replay(f"master-00034:{ply}")


class ClosedCenter(QueueCase):
    def test_knight_reroutes_only_while_the_pawn_chase_is_available(self):
        board = position(5)
        name = "chased_knight_reroutes_to_defend_locked_pawn"
        lines = self.assertWitness(board, "c6e7", name, "Nce7 Nf3 Ng6", {chess.C2: None, chess.C4: "P"})
        self.assertIn("Nd4 c3", lines)
        self.assertFeature(board.mirror(), "c3e2", name)
        self.assertChoices([("master-00034:5", (), "Nce7"),
                            ("master-00034:5", [(chess.C2, chess.C4)], "Nd4")])

    def test_pawn_support_and_bishop_development(self):
        self.assertWitness(position(8), "h2h4", "pawn_supported_edge_push_threatens_to_chase_knight",
                           "h4 Nxh4 gxh4", {chess.G3: None, chess.G2: "P"})
        self.assertFeature(position(8), "h2h4", "pawn_supported_edge_push_threatens_to_chase_knight",
                           {chess.F8: None, chess.C5: "b"})
        self.assertChoices([("master-00034:8", [(chess.G1, chess.F3)], "h4"),
                            ("master-00034:8", [(chess.F8, chess.C5)], "Nc3"),
                            ("master-00034:8", [(chess.G3, chess.G2)], "Be3")])
        self.assertFeature(position(9), "f8c5", "bishop_develops_beyond_future_support_of_locked_pawn",
                           {chess.D5: None, chess.D4: "P"})
        self.assertFeature(position(11), "d7d6", "pawn_supports_bishop_and_locked_king_pawn_together",
                           {chess.C5: None, chess.F8: "b"})

    def test_pawn_capture_allows_a_queen_fork_after_every_evasion(self):
        board = position(17)
        name = "bishop_takes_pawn_allowing_forcing_queen_fork"
        lines = self.assertWitness(board, "c5b4", name, "Bxb4 Qa4+ Bd7 Qxb4", {chess.C4: None, chess.C2: "P"})
        self.assertFeature(board.mirror(), "c4b5", name)
        board.push_san("Bxb4")
        board.push_san("Qa4+")
        self.assertEqual(lines, {f"Bxb4 Qa4+ {board.san(m)} Qxb4" for m in board.legal_moves})
        self.assertChoices([("master-00034:17", (), "Bb6"),
                            ("master-00034:17", [(chess.C4, chess.C2)], "Bxb4")])

    def test_rook_file_expansion_changes_the_pawn_recapture(self):
        line = "a4 Rxa4 Rxa4 Bxa4 Qxa4"
        self.assertWitness(position(25), "c7b6", "inside_pawn_recaptures_avoiding_opposing_rook_pawn_expansion",
                           "axb6 " + line, {chess.B4: None, chess.B3: "P"})
        name = "rook_and_queen_cover_edge_expansion_on_contested_file"
        self.assertWitness(position(26), "a2a4", name, line, {chess.A1: None, chess.B1: "R"})
        self.assertFeature(position(36), "a2a4", name, {chess.D1: None, chess.D2: "Q"})
        self.assertChoices([("master-00034:25", (), "cxb6"),
                            ("master-00034:25", [(chess.B4, chess.B3)], "axb6"),
                            ("master-00034:26", (), "a4"),
                            ("master-00034:26", [(chess.A1, chess.B1)], "Nc3")])

    def test_queen_support_for_exchange_beside_king(self):
        name = "queen_lines_up_for_bishop_exchange_beside_king"
        self.assertFeature(position(23), "d8d7", name)
        self.assertQueueLine("master-00034:27", [(None, "d8c8", name, {chess.H2: None, chess.H3: "P"})])
        self.assertWitness(position(28), "f2f3", "pawn_covers_knight_entry_on_queen_bishop_diagonal",
                           "f3 Ng4 fxg4", {chess.C8: None, chess.D8: "q"})
        self.assertWitness(position(29), "d7h3", "bishop_challenges_king_defender_with_safe_queen_recapture",
                           "Bh3 Bxh3 Qxh3", {chess.C8: None, chess.D8: "q"})
        self.assertChoices([("master-00034:29", (), "Bh3"),
                            ("master-00034:29", [(chess.C8, chess.D8)], "h6")])

    def test_rook_capture_allows_a_knight_tempo_without_sideways_escape(self):
        name = "pawn_captures_bishop_avoiding_knight_tempo_on_restricted_rook"
        self.assertWitness(position(31), "g7f6", name, "Rxf6 Ne4", {chess.C3: None, chess.E2: "N"})
        self.assertWitness(position(33), "g7f6", name, "Rxf6 Ne4", {chess.G6: None, chess.E7: "n"})
        self.assertFeature(position(34), "c3e4", "knight_centralizes_against_rook_with_no_safe_sideways_move",
                           {chess.G6: None, chess.E7: "n"})
        self.assertChoices([("master-00034:33", (), "gxf6"),
                            ("master-00034:33", [(chess.G6, chess.E7)], "Rxf6")])


class Counterattacks(QueueCase):
    def test_capturing_rook_removes_the_guard_of_the_knight_fork(self):
        self.assertWitness(position(46), "g3h4", "taking_rook_abandons_guard_against_checking_knight_fork",
                           "gxh4 Nf4+ Kh1 Nxe2", {chess.G6: None, chess.E7: "n"})

    def test_knight_fork_and_counterattack_with_check(self):
        self.assertWitness(position(52), "e6g5", "safe_knight_fork_allows_exchange_after_queen_retreat",
                           "Ng5 Qf5 Nxf7 Qxf7", {chess.H6: None, chess.H5: "r"})
        name = "knight_counterattacks_queen_with_check_before_recovering_knight"
        self.assertWitness(position(51), "g6f4", name, "Nf4 Nxf8 Nxe2+ Rxe2 Kxf8")
        lines = self.assertWitness(position(53), "g6f4", name, "Nf4 Nxh3 Nxe2+ Rxe2 Rxh3",
                                   {chess.E2: None, chess.C2: "Q"})
        self.assertIn("Nf4 Nxf7 Nxe2+ Rxe2 Kxf7", lines)
        self.assertChoices([("master-00034:52", (), "Ng5"), ("master-00034:53", (), "Nf4"),
                            ("master-00034:53", [(chess.E2, chess.C2)], "Qf5")])

    def test_accepting_knight_opens_file_for_check_or_pin(self):
        name = "knight_attacks_queen_offering_pawn_capture_to_open_king_file"
        self.assertWitness(position(51), "g6f4", name, "Nf4 gxf4 Rg6+", {chess.H6: None, chess.H5: "r"})
        self.assertWitness(position(53), "g6f4", name, "Nf4 gxf4 Rg6", {chess.G1: None, chess.H1: "K"})

    def test_pawn_advance_vacates_a_queen_check_on_the_rook_file(self):
        exchange = "Qd5+ Qf7 Qxf7+ Kxf7 Rxd6"
        self.assertWitness(position(60), "d5d6", "center_push_frees_queen_check_with_rook_recovery",
                           "d6 cxd6 " + exchange, {chess.D1: None, chess.C1: "R"})
        name = "queen_check_allows_rook_to_recover_pawn_after_queen_trade"
        self.assertWitness(position(62), "e4d5", name, exchange, {chess.D7: None, chess.F7: "q"})
        self.assertFeature(position(62).mirror(), "e5d4", name)

    def test_rook_check_draws_queen_onto_back_rank(self):
        name = "rook_check_draws_queen_onto_pin_for_second_rook"
        self.assertWitness(position(72), "d8f8", name, "Rxf8+ Qxf8 Rd8 Qxd8 Qxd8+",
                           {chess.B8: None, chess.B6: "Q"})
        self.assertFeature(position(72).mirror(), "d1f1", name)
        self.assertWitness(position(74), "d1d8", "rook_joins_queen_against_pinned_back_rank_queen",
                           "Rd8 Qxd8 Qxd8+", {chess.B8: None, chess.B6: "Q"})
        self.assertChoices([("master-00034:72", (), "Rxf8+"), ("master-00034:74", (), "Rd8")])

    def test_rook_reinforces_pin_with_or_without_queen_trade(self):
        name = "rook_covers_pinned_piece_through_back_rank_exchange"
        self.assertWitness(position(69), "h5f5", name, "Rf5 Rxf8+ Qxf8 Qxf8+ Rxf8")
        self.assertWitness(position(75), "h5f5", name, "Rf5 Rxf8+ Rxf8", {chess.G3: None, chess.G4: "P"})
        self.assertChoices([("master-00034:75", (), "Rf5"),
                            ("master-00034:75", [(chess.G3, chess.G4)], "Qxd8")])
