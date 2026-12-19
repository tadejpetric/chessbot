"""Blocked knight development, the pin on c3 and the open files it leaves."""

import chess

from dataloader import replay
from rules import analyze
from rules.geometry import line_san
from tests.queue_case import QueueCase


class PetrovTests(QueueCase):
    def test_c_pawn_blocks_two_knight_tempos(self):
        control = {chess.C3: None, chess.C2: "P"}
        feature = "knight_invites_e_pawn_advance_with_safe_d_file_post"
        board = replay("master-00024:3")
        analysis = self.assertFeature(board, "g8f6", feature, control)
        self.assertIn("Nf6 e5 Nd5", [line_san(board, line) for match in analysis.matches
                                      if match.rule == feature for line in match.lines])
        self.assertFeature(replay("master-00024:5"), "d8d5",
                           "queen_takes_center_pawn_with_knight_tempo_blocked", control)
        for ply in (6, 8):
            self.assertFeature(replay(f"master-00024:{ply}"), "g1f3",
                               "knight_joins_c_pawn_control_of_center_against_advanced_queen", control)

    def test_castling_releases_the_queen_attack(self):
        self.assertQueueLine("master-00024:14", [
            ("b1c3", "b1c3", "pawn_guarded_knight_develops_with_tempo_against_central_queen",
             {chess.D5: None, chess.D8: "q"}),
            ("f8b4", "d5d7", "queen_evades_knight_keeping_center_pressure_and_long_castling",
             {chess.G4: None, chess.C8: "b"}),
            ("e1g1", "e1g1", "castle_unpins_knight_attacking_queen",
             {chess.B4: None, chess.F8: "b"}),
            (None, "d5a5", "queen_evades_knight_behind_bishop_attacking_it",
             {chess.B4: None, chess.F8: "b"}),
        ])

    def test_pawn_chases_in_the_isolated_queen_pawn_structure(self):
        self.assertQueueLine("master-00024:18", [
            ("a2a3", "d4d5", "isolated_d_pawn_attacks_knight_with_knight_recapture",
             {chess.C6: None, chess.B8: "n"}),
            (None, "b4c3", "chased_bishop_trades_knight_with_safe_queen_capture_of_pawn",
             {chess.A3: None, chess.A2: "P"}),
        ])

    def test_bishop_trade_with_tempo_undercuts_knight_jump(self):
        feature = "knight_hits_attacking_bishop_with_pawn_tempo_after_exchange"
        self.assertFeature(replay("master-00015:8"), "c3d5", feature)
        for ply in (22, 24, 26):
            board = replay(f"master-00024:{ply}")
            self.assertTrue(board.is_legal(chess.Move.from_uci("f3e5")))
            self.assertFalse(any(m.rule == feature and m.move.uci() == "f3e5" for m in analyze(board).matches))
            board.remove_piece_at(chess.E2)
            self.assertFeature(board, "f3e5", feature)

    def test_bishop_chase_clears_the_diagonal(self):
        board = replay("master-00024:27")
        feature = "bishop_escapes_pawn_with_route_to_knight_guarded_center"
        analysis = self.assertFeature(board, "g4f5", feature, {chess.E6: None, chess.E5: "p"})
        self.assertIn("Bf5 Nh4 Be4", [line_san(board, line) for match in analysis.matches
                                      if match.rule == feature for line in match.lines])
        self.assertFeature(replay("master-00024:29"), "f5e4",
                           "bishop_evades_knight_to_attack_shelter_from_supported_center",
                           {chess.H4: None, chess.F3: "N"})

    def test_both_pawn_recaptures_double_the_shelter(self):
        self.assertQueueLine("master-00024:30", [
            ("h4g6", "h4g6", "rim_knight_trades_bishop_doubling_shelter_pawns",
             {chess.H7: None, chess.H6: "p"}),
            (None, "h7g6", "outer_pawn_takes_knight_preserving_pawn_in_front_of_castled_rook",
             {chess.F7: None, chess.F6: "p"}),
        ])

    def test_rook_chase_and_knight_clearance(self):
        self.assertQueueLine("master-00024:34", [
            ("b5c5", "b5c5", "rook_escapes_pawn_to_join_bishop_against_knight_in_front_of_queen",
             {chess.F3: None, chess.E2: "B"}),
            ("f6d7", "f6d7", "second_knight_chases_rook_pinning_knight_to_queen",
             {chess.C5: None, chess.G5: "R"}),
            ("c5g5", "c5g5", "rook_escapes_knight_to_attack_pawn_on_king_file",
             {chess.D7: None, chess.F6: "n"}),
            ("c6e7", "c6e7", "knight_covers_rook_entry_and_uncovers_queen_attack_on_loose_pawn",
             {chess.B7: None, chess.B6: "p"}),
            (None, "h3h4", "outside_pawn_prepares_break_beside_fifth_rank_rook",
             {chess.G6: None, chess.H7: "p"}),
        ])

    def test_rook_and_other_knight_change_the_clearance_together(self):
        feature = "knight_covers_rook_entry_and_uncovers_queen_attack_on_loose_pawn"
        for rook in (chess.B5, chess.G5):
            for knight in (chess.F6, chess.D7):
                with self.subTest(rook=rook, knight=knight):
                    board = replay("master-00024:33")
                    board.set_piece_at(rook, board.remove_piece_at(chess.B5))
                    board.set_piece_at(knight, board.remove_piece_at(chess.F6))
                    self.assertTrue(board.is_valid())
                    self.assertTrue(board.is_legal(chess.Move.from_uci("c6e7")))
                    self.assertEqual(any(m.rule == feature and m.move.uci() == "c6e7"
                                         for m in analyze(board).matches),
                                     rook == chess.G5 and knight == chess.D7)

    def test_bishop_on_the_recapture_diagonal_across_two_roots(self):
        first = "queen_takes_on_seventh_with_bishop_recapture_attacking_rook"
        second = "queen_takes_pawn_attacking_two_bishops_instead_of_trading"
        for ply, candidate, feature in ((42, "b3b7", first), (43, "c7c3", second)):
            with self.subTest(ply=ply):
                board = replay(f"master-00024:{ply}")
                for control in ({chess.E4: "P"}, {chess.D5: "p"}, {chess.F3: "N"}):
                    self.assertFeature(board, candidate, feature, control)
                board.set_piece_at(chess.G2, board.remove_piece_at(chess.F3))
                self.assertEqual(any(m.rule == feature for m in analyze(board).matches), ply == 42)
        self.assertFeature(replay("master-00024:42"), "c1d2",
                           "bishop_develops_to_back_rook_and_guard_pawn_against_heavy_pieces",
                           {chess.C8: None, chess.A8: "r"})

    def test_defender_on_third_and_bishop_skewer(self):
        self.assertFeature(replay("master-00024:45"), "c8c3",
                           "rook_escapes_bishop_down_file_taking_loose_third_rank_pawn",
                           {chess.C1: None, chess.D2: "B"})
        self.assertQueueLine("master-00024:47", [
            ("c3a3", "c3b3", "chased_rook_slides_onto_other_bishops_file",
             {chess.B7: None, chess.A6: "B"}),
            ("d2b4", "d2b4", "bishop_attacks_rook_and_pins_knight_to_other_rook",
             {chess.F8: None, chess.E8: "r"}),
            (None, "a3b3", "chased_rook_slides_onto_other_bishops_file",
             {chess.B7: None, chess.G2: "B"}),
        ])

    def test_rooks_can_counterattack_both_bishops(self):
        control = {chess.E7: None, chess.D6: "B"}
        self.assertQueueLine("master-00024:51", [
            ("f8e8", "f8e8", "rook_evades_bishop_leaving_both_bishops_under_rook_attack", control),
            (None, "b7a6", "bishop_wins_pawn_escaping_simultaneous_rook_attacks", control),
        ])

    def test_bishop_replaces_rook_on_different_files(self):
        for ply, candidate, expected, rule in (
            (54, "g5b5", "Rb5 Rxb5 Bxb5", "rook_contests_invading_rooks_file_with_bishop_recapture"),
            (56, "g5b5", "Rb5 Rxb5 Bxb5", "rook_contests_invading_rooks_file_with_bishop_recapture"),
            (64, "c5c8", "Rc8 Rxc8 Bxc8", "rook_contests_back_rank_with_safe_bishop_recapture"),
            (68, "c4c8", "Rc8+ Rxc8 Bxc8", "rook_contests_back_rank_with_safe_bishop_recapture"),
            (70, "c3c8", "Rc8+ Rxc8 Bxc8", "rook_contests_back_rank_with_safe_bishop_recapture"),
        ):
            with self.subTest(ply=ply):
                board = replay(f"master-00024:{ply}")
                analysis = self.assertFeature(board, candidate, rule, {chess.A6: None, chess.A5: "B"})
                if ply in (54, 56):
                    other = board.copy(stack=False)
                    other.set_piece_at(chess.D3, other.remove_piece_at(chess.A6))
                    self.assertFeature(other, candidate, rule)
                self.assertIn(expected, [line_san(board, line) for match in analysis.matches
                                         if match.rule == rule for line in match.lines])

    def test_covering_the_rook_block_and_doubling_against_it(self):
        board = replay("master-00024:55")
        rule = "knight_covers_rook_block_against_back_rank_check"
        analysis = self.assertFeature(board, "d7f6", rule, {chess.E7: None, chess.F8: "r"})
        self.assertIn("Nf6 Rc8+ Re8 Rxe8+ Nxe8", [line_san(board, line) for match in analysis.matches
                                                 if match.rule == rule for line in match.lines])
        for control in ({chess.F6: None, chess.D7: "n"}, {chess.A6: None, chess.D3: "B"}):
            self.assertFeature(replay("master-00024:58"), "g5c5",
                               "double_behind_bishop_supported_rook_with_checking_recapture", control)

    def test_doubled_pawn_break_and_repeated_knight_pressure(self):
        self.assertFeature(replay("master-00024:65"), "g6g5",
                           "front_doubled_pawn_reaches_fourth_safely_in_rook_ending",
                           {chess.H3: None, chess.H4: "P"})
        self.assertFeature(replay("master-00024:66"), "h3h4",
                           "pawn_restrains_front_doubled_pawn_in_rook_ending",
                           {chess.C4: None, chess.C5: "R"})
        for ply in (77, 87):
            self.assertFeature(replay(f"master-00024:{ply}"), "f6e4",
                               "knight_attacks_both_pawns_in_chain_reinforcing_rook",
                               {chess.F2: None, chess.A2: "P"})
