"""Mirrored exchanges, counterattacks and queen clearances in Hersvik–Carlsen."""

import chess

from dataloader import replay
from rules.geometry import line_san, material_gain, play
from tests.queue_case import QueueCase


class HersvikTests(QueueCase):
    def witness(self, ply, candidate, feature, control, expected):
        board = replay(f"master-00020:{ply}")
        analysis = self.assertFeature(board, candidate, feature, control)
        evidence, = [e for e in analysis.matches if e.rule == feature and e.move.uci() == candidate]
        self.assertEqual({line_san(board, line) for line in evidence.lines}, expected)
        return board, evidence

    def test_long_diagonal_development_and_d_pawn_break(self):
        self.assertQueueLine("master-00020:6", [
            ("g2g3", "g2g3", "prepare_fianchetto_opposite_queen_knight_behind_c_pawn",
             {chess.C6: None, chess.B8: "n"}),
            ("g7g6", "d7d5", "four_knights_d_pawn_break_with_queen_backing_exchange",
             {chess.F6: None, chess.G8: "n"}),
            ("f1g2", "d2d4", "four_knights_d_pawn_break_with_queen_backing_exchange",
             {chess.F3: None, chess.G1: "N"}),
            (None, "d7d6", "support_c_pawn_while_behind_in_fianchetto_development",
             {chess.G2: None, chess.F1: "B"}),
        ])

    def test_b_file_exchanges_for_both_sides(self):
        challenge = "knight_backed_c_pawn_takes_b_pawn_attacking_knight"
        restore = "a_pawn_takes_knight_attacker_with_b_file_rook_behind"
        self.witness(19, "c5b4", challenge, {chess.C3: None, chess.A2: "N"}, {"cxb4 axb4"})
        self.witness(20, "a3b4", restore, {chess.B1: None, chess.A1: "R"}, {"axb4 Nxb4 Rxb4"})
        self.witness(22, "c4b5", challenge, {chess.C6: None, chess.A7: "n"}, {"cxb5 axb5"})
        self.witness(23, "a6b5", restore, {chess.B8: None, chess.A8: "r"}, {"axb5 Nxb5 Rxb5"})

    def test_knight_exchange_draws_bishop_from_rook_diagonal(self):
        feature = "checking_knight_exchange_draws_bishop_from_diagonal_to_rook"
        board, _ = self.witness(30, "e4f6", feature, {chess.G7: None, chess.H8: "b"},
                                {"Nxf6+ Bxf6 Bh6"})
        self.assertFeature(board.mirror(), "e5f3", feature)
        self.witness(31, "g7f6", "bishop_takes_checking_knight_avoiding_doubled_pawns",
                     {chess.E7: None, chess.E6: "p"}, {"Bxf6", "exf6"})
        self.witness(35, "c6d4", "knight_evades_bishop_with_route_to_counterattack_after_pawn_push",
                     {chess.H6: None, chess.D2: "B"}, {"Nd4 e3 Nf5"})
        self.witness(37, "f6h8", "bishop_evades_knight_into_corner_beyond_bishop_exchange",
                     {chess.H6: None, chess.D2: "B"}, {"Bh8", "Bg7 Bxg7 Kxg7"})

    def test_counterattack_covers_every_reply_and_both_recaptures(self):
        board = replay("master-00020:44")
        feature = "pawn_counterattack_on_knight_recovers_material_after_bishop_loss"
        analysis = self.assertFeature(board, "g3g4", feature, {chess.E4: None, chess.C3: "N"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        child = play(board, witness.move)
        self.assertEqual({line[1] for line in witness.lines}, set(child.legal_moves))
        loss = child.parse_uci("h6g5")
        self.assertEqual({line_san(board, line) for line in witness.lines if line[1] == loss},
                         {"g4 hxg5 gxf5 Bxf5 Nxg5", "g4 hxg5 gxf5 gxf5 Nxg5"})
        for line in witness.lines:
            b = board.copy(stack=False)
            gain = 0
            for move in line:
                gain += material_gain(b, move) * (1 if b.turn == board.turn else -1)
                b.push(move)
            self.assertGreaterEqual(gain, 0 if line[1] == loss else 1)
        self.assertFeature(board.mirror(), "g6g5", feature)

    def test_opposed_queen_clearances(self):
        feature = "knight_takes_pawn_with_matching_queen_clearance_against_bishop"
        board, _ = self.witness(48, "e4g5", feature, {chess.D2: None, chess.E2: "Q"},
                                {"Nxg5 e6 e4 Qxg5 Qxg5", "Nxg5 e5 e4 Qxg5 Qxg5"})
        self.assertFeature(board.mirror(), "e5g4", feature)
        self.assertFeature(board, "e4g5", feature, {chess.F5: None, chess.D7: "b"})

    def test_h_pawn_and_d_pawn_under_pressure(self):
        self.witness(58, "e2g4", "queen_trade_interposes_for_unprotected_h_pawn",
                     {chess.E4: None, chess.G2: "B"}, {"Qg4 Qxg4+ hxg4"})
        self.witness(63, "d6d5", "lateral_rook_and_queen_back_d_pawn_push_into_battery",
                     {chess.H5: None, chess.H8: "r"}, {"d5 Qxd5 Rxd5 Bxd5 Qxd5"})
        self.witness(69, "f6e7", "bishop_prevents_rook_entry_between_b_and_d_pawns",
                     {chess.D4: None, chess.D3: "P"}, {"Be7 Rc5 Bxc5"})

    def test_rook_invasion_and_exchange_order(self):
        self.witness(75, "e6e5", "e_pawn_break_clears_d_pawn_advance_to_join_rook",
                     {chess.G3: None, chess.G5: "r"}, {"e5 dxe5 d4 exd4 Qxd4"})
        self.witness(77, "g3g1", "rook_exchange_draws_king_back_before_other_rook_invades_third",
                     {chess.C8: None, chess.H8: "r"}, {"Rxg1 Kxg1 Rc3"})
        self.witness(80, "e2b5", "queen_wins_pawn_with_bishop_behind_on_same_diagonal",
                     {chess.F1: None, chess.G2: "B"}, {"Qxb5 Qxb5 Bxb5"})
        feature = "queen_backed_bishop_takes_on_b_file_with_tempo_against_queen"
        self.witness(89, "e7b4", feature, {chess.B8: None, chess.C8: "r"},
                     {"Bxb4 Qxb4 Rxb4 Rxb4 Qxb4", "Bxb4 Rxb4 Rxb4"})
        self.witness(91, "e7b4", feature, {chess.D2: None, chess.E2: "Q"}, {"Bxb4 Qxb4 Qxb4"})

    def test_bishop_must_reach_pawn_before_queen_joins_it(self):
        feature = "queen_attacks_pawn_chain_joining_bishop_against_base"
        self.assertFeature(replay("master-00020:97"), "b2c3", feature, {chess.D2: None, chess.B4: "b"})
        self.witness(98, "e2d3", "bishop_cuts_queen_support_so_king_can_take_capturing_bishop",
                     {chess.F1: None, chess.D1: "Q"}, {"Bd3 Bxe3 Kxe3", "Bd3 Qxd3 Qxd3"})
        self.assertQueueLine("master-00020:95", [
            ("b4d2", "b4d2", "queen_backed_bishop_pressures_pawn_next_to_king", None),
            ("d1f1", "e2d3", "bishop_steps_in_front_of_advanced_bishop_attacking_g_pawn", None),
            ("b2c3", "b2c3", feature, None),
            ("e2d3", "e2d3", "bishop_cuts_queen_support_so_king_can_take_capturing_bishop", None),
            (None, "d2e1", "bishop_enters_back_rank_beside_queen_with_diagonal_queen_cover",
             {chess.C3: None, chess.B2: "q"}),
        ])
