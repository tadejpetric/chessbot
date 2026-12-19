"""The Berlin center, knight routes and intermezzo in Hitzgerova–Carlsen."""

import chess

from dataloader import replay
from rules import analyze
from rules.geometry import line_san
from tests.queue_case import QueueCase


class HitzgerovaTests(QueueCase):
    def witness(self, ply, candidate, feature, control, expected):
        board = replay(f"master-00022:{ply}")
        analysis = self.assertFeature(board, candidate, feature, control)
        lines = {line_san(board, line) for match in analysis.matches
                 if match.rule == feature and match.move.uci() == candidate for line in match.lines}
        self.assertEqual(lines, expected)

    def test_castling_and_the_king_pawn(self):
        self.witness(6, "e1g1", "castle_to_chase_knight_taking_king_pawn",
                     {chess.F6: None, chess.G8: "n"}, {"O-O Nxe4 Re1"})
        self.assertQueueLine("master-00022:7", [
            ("a7a6", "f8c5", "develop_bishop_against_f_pawn_when_queen_guards_king_pawn",
             {chess.E2: None, chess.D1: "Q"}),
            ("b5a4", "b5c6", "chased_bishop_removes_sole_center_defender_doubling_pawns",
             {chess.E5: None}),
            (None, "f8d6", "bishop_guards_king_pawn_with_supported_chase_available",
             {chess.A6: None, chess.A7: "p"}),
        ])

    def test_competing_pawn_breaks(self):
        for ply in (14, 20):
            self.assertFeature(replay(f"master-00022:{ply}"), "a2a4",
                               "edge_break_joins_queen_against_defended_b_pawn",
                               {chess.A6: None, chess.A7: "p"})
        for ply in (16, 18):
            self.witness(ply, "d2d4", "d_pawn_break_with_c_pawn_recapture_and_queen_guarding_e_pawn",
                         {chess.C3: None, chess.C2: "P"}, {"d4 exd4 cxd4"})

    def test_open_d_file_requires_removing_knight_recapture(self):
        self.witness(24, "d4e5", "central_exchange_exposes_queen_on_open_d_file",
                     {chess.A5: None, chess.C6: "n"}, {"dxe5 dxe5 Rd1"})

    def test_interposition_and_queen_cover_change_the_break(self):
        self.witness(26, "f1d1", "rook_attacks_queen_without_knight_block_against_center",
                     {chess.A5: None, chess.C4: "n"}, {"Rd1 Qxd1+ Bxd1"})
        self.witness(34, "c3c4", "c_pawn_challenges_b_pawn_with_recapture_against_knight",
                     {chess.E7: None, chess.E6: "q"}, {"c4 Nxc4 bxc4"})
        self.witness(36, "b3b4", "lock_b_pawns_clearing_bishop_recapture_on_edge",
                     {chess.C2: None, chess.B1: "B"}, {"b4 bxa4 Bxa4"})

    def test_queen_must_survive_the_recapture(self):
        feature = "bishop_takes_central_knight_with_queen_recapture"
        self.assertFeature(replay("master-00005:24"), "e3d4", feature)
        board = replay("master-00022:49")
        self.assertNotIn(feature, {match.rule for match in analyze(board).matches})
        for step in ("Bxd5", "cxd5", "Qxd5", "Rxd5"):
            board.push_san(step)

    def test_knight_route_to_three_targets(self):
        feature = "knight_routes_to_bishop_and_two_pawns"
        for ply in (50, 52, 54, 56):
            board = replay(f"master-00022:{ply}")
            for control in ({chess.D3: "P"}, {chess.C5: None, chess.A7: "b"},
                            {chess.B4: None, chess.B5: "p"}):
                self.assertFeature(board, "f3e1", feature, control)
            self.assertFeature(board.mirror(), "f6e8", feature)
        # One possible continuation allowing the route.
        board = replay("master-00022:54")
        for step in ("Ne1", "Bxd5", "Rxd5", "Nb7", "Nd3"):
            board.push_san(step)
        self.assertTrue({chess.C5, chess.B4, chess.E5} <= set(board.attacks(chess.D3)))

    def test_pin_and_intermediate_check(self):
        self.assertQueueLine("master-00022:60", [
            ("e2g4", "e2g4", "pawn_guarded_queen_pins_pawn_attacking_knight",
             {chess.G8: None, chess.H8: "k"}),
            ("g8h8", "g8h8", "king_unpins_pawn_attacking_queen_guarded_knight",
             {chess.G4: None, chess.E2: "Q"}),
            (None, "f5h6", "knight_uncovers_queen_trade_with_check_in_reserve",
             {chess.D8: None, chess.E8: "r"}),
        ])
        self.witness(64, "h6f7", "knight_forks_king_and_rook_before_pawn_takes_queen",
                     {chess.H3: None, chess.H2: "P"}, {"Nxf7+ Kg7 hxg4", "Nxf7+ Kg8 hxg4"})

    def test_existing_pawn_defense_of_fork(self):
        board = replay("master-00022:75")
        feature = "minor_piece_covers_king_rook_fork_including_second_knight"
        self.assertNotIn(feature, {match.rule for match in analyze(board).matches})
        board.set_piece_at(chess.G5, board.remove_piece_at(chess.G6))
        self.assertFeature(board, "f7h6", feature)
        self.witness(75, "c7c6", "rook_backed_flank_break_against_advanced_center_pawn",
                     {chess.D5: None, chess.D4: "P"}, {"c6 dxc6 Rcxc6", "c6 dxc6 Rdxc6"})

    def test_outside_passer_and_c_file_blockade(self):
        self.assertQueueLine("master-00022:76", [
            ("d3a6", "d3a6", "bishop_removes_passer_blocker_with_tempo_on_rook",
             {chess.C8: None, chess.B8: "r"}),
            ("c8c7", "c8a8", "rook_counterattacks_bishop_in_front_of_outside_passer",
             {chess.A5: None, chess.A4: "P"}),
            (None, "a6c4", "bishop_clears_outside_passer_while_guarding_attacked_pawn",
             {chess.D5: None, chess.D4: "P"}),
        ])
        self.assertFeature(replay("master-00022:80"), "e3d5", "knight_takes_center_pawn_forking_rook_and_bishop",
                           {chess.C7: None, chess.A7: "r"})
        self.witness(82, "d5c3", "knight_takes_bishop_blocking_doubled_rooks_with_pawn_recovery",
                     {chess.C1: None, chess.D1: "R"}, {"Nxc3 bxc3 Rxc3"})
