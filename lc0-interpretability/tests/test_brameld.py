"""Regression positions from Carlsen–Brameld."""

import chess

from dataloader import replay
from tests.queue_case import QueueCase


class BrameldTests(QueueCase):
    def test_second_queue_game_pawn_and_knight_tempo(self):
        self.assertQueueLine("master-00002:0", (
            ("e2e4", "d2d4", "supported_center_pawn_advance", {}),
            ("g8f6", "e7e5", "pawn_meets_opposing_center_pawn", {chess.E4: None, chess.E3: "P"}),
            ("e4e5", "e4e5", "attacked_center_pawn_advances_against_knight", {chess.F6: None, chess.H6: "n"}),
            ("f6d5", "f6d5", "knight_evades_pawn_to_own_center", {chess.C2: None, chess.C4: "P"}),
            ("d2d4", "c2c4", "flank_pawn_chases_knight_beside_advanced_pawn", {chess.D5: None, chess.B6: "n"}),
            ("d7d6", "d7d6", "supported_pawn_challenges_piece_in_own_center", {chess.E5: None, chess.F5: "P"}),
            ("g1f3", "c2c4", "flank_pawn_challenges_occupied_center", {}),
            ("c8g4", "d6e5", "pawn_captures_piece_in_own_center", {chess.E5: None}),
            (None, "c2c4", "flank_pawn_challenges_occupied_center", {}),
        ))

    def test_second_queue_game_bishop_activity_and_development(self):
        self.assertQueueLine("master-00002:9", (
            ("e7e6", "e7e6", "pawn_defends_knight_and_opens_bishop_diagonal", {chess.F8: None}),
            ("e1g1", "h2h3", "pawn_chases_bishop_pinning_knight", {chess.G4: None, chess.H5: "b"}),
            ("d5b6", "d6e5", "pawn_captures_piece_in_own_center", {}),
            ("c4e2", "c4e2", "bishop_retreat_guards_knight_against_bishop", {chess.B6: None, chess.D7: "n"}),
            ("f8e7", "b8c6", "knight_develops_against_pawn_under_bishop_pressure", {chess.F3: None}),
            ("h2h3", "e5d6", "pawn_capture_invites_adjacent_bishop_recapture", {chess.E7: None, chess.F8: "b"}),
            ("g4h5", "g4f5", "bishop_retreat_attacks_pawn_that_chased_it", {chess.H3: None, chess.H2: "P"}),
            ("c1f4", "e5d6", "pawn_capture_invites_adjacent_bishop_recapture", {chess.E7: None}),
            ("b8c6", "b8c6", "knight_develops_against_pawn_under_bishop_pressure", {chess.H5: None}),
        ))

    def test_knight_recapture_clears_bishop_exchange(self):
        board = replay("master-00002:19")
        feature = "knight_recapture_allows_bishop_exchange_with_queen_tempo"
        analysis = self.assertFeature(board, "d6e5", feature, {chess.H5: None, chess.G6: "b"})
        line = next(m.lines[0] for m in analysis.matches if m.rule == feature)
        self.assertEqual([m.uci() for m in line], ["d6e5", "f3e5", "h5e2"])

    def test_second_queue_game_queenside_expansion(self):
        self.assertQueueLine("master-00002:18", (
            ("c2c3", "c2c3", "pawn_defends_center_against_knight_capture", {chess.C6: None, chess.A5: "n"}),
            ("e8g8", "d6e5", "knight_backs_capture_in_own_center", {chess.C6: None, chess.A5: "n"}),
            ("b1d2", "b1d2", "developing_knight_guards_attacked_knight", {chess.C3: None, chess.C2: "P"}),
            ("d6d5", "d6e5", "pawn_captures_piece_in_own_center", {}),
            ("b2b4", "a2a4", "edge_pawn_advances_with_queen_recapture", {chess.B6: None, chess.D7: "n"}),
            ("a7a5", "a7a5", "rook_backed_edge_pawn_challenges_flank_pawn", {chess.A8: None, chess.B8: "r"}),
            ("a2a3", "b4b5", "flank_pawn_escapes_pawn_and_attacks_minor", {chess.A5: None}),
            ("d8d7", "a5b4", "knight_backed_edge_capture_opens_rook_file", {chess.A8: None, chess.B8: "r"}),
            ("d1c2", "b4b5", "flank_pawn_escapes_pawn_and_attacks_minor", {chess.C6: None, chess.B8: "n"}),
            ("h5g6", "h5g6", "bishop_attacks_queen_with_inner_pawn_support", {chess.C2: None, chess.B3: "Q"}),
        ))

    def test_second_queue_game_bishop_exchanges_around_king_shelter(self):
        queen_retreat = "queen_evades_bishop_behind_contested_pawn"
        shelter_preservation = "bishop_exchanges_to_preserve_king_shelter"
        queen_support = "queen_backs_bishop_exchange_into_king_shelter"
        self.assertQueueLine("master-00002:28", (
            ("e2d3", "c2b3", queen_retreat, {chess.B6: None, chess.C8: "n"}),
            ("f8c8", "g6d3", shelter_preservation, {chess.G8: None, chess.H8: "k"}),
            ("f1b1", "d3g6", queen_support, {chess.C2: None, chess.B3: "Q"}),
            ("e7f8", "g6d3", shelter_preservation, {}),
            ("h3h4", "d3g6", queen_support, {}),
            ("c6e7", "g6d3", shelter_preservation, {}),
        ))

    def test_second_queue_game_flank_pawns_and_queen_exchange(self):
        self.assertQueueLine("master-00002:34", (
            ("g2g3", "h4h5", "edge_pawn_thrust_with_bishop_countercheck", {chess.C2: None, chess.B3: "Q"}),
            ("d7a4", "h7h6", "edge_pawn_leaves_bishop_countercheck_target", {chess.E7: None, chess.C6: "n"}),
            ("f3e1", "d2b3", "rook_backed_knight_screens_queen_exchange", {chess.B6: None, chess.B8: "n"}),
            ("a4c2", "a4c2", "queen_trades_with_bishop_recapture", {chess.C2: "R"}),
            ("d3c2", "d3c2", "bishop_takes_queen_without_leaving_bishop_hanging", {chess.G6: None, chess.B3: "b"}),
            ("g6c2", "g6c2", "bishop_exchanges_to_preserve_king_shelter", {}),
            ("e1c2", "e1c2", "unrecapturable_piece_capture", {}),
        ))

    def test_second_queue_game_queenside_pressure_after_queen_trade(self):
        pawn_escape = "pawn_leaves_knight_attack_under_knight_cover"
        self.assertQueueLine("master-00002:41", (
            ("b6a4", "b6a4", "flank_knight_threatens_undefended_pawn", {chess.C3: None}),
            ("b1b3", "b1b3", "rook_lifts_to_guard_pawn_attacked_by_knight", {chess.A4: None, chess.B6: "n"}),
            ("b7b6", "b7b6", "pawn_prepares_rook_backed_break", {chess.C7: None}),
            ("g1f1", "c3c4", pawn_escape, {chess.D2: None, chess.F3: "N"}),
            ("c7c5", "c7c5", "pawn_break_with_rook_and_pawn_support", {chess.B6: None, chess.B7: "p"}),
            ("b4c5", "d4c5", "central_pawn_captures_to_open_knight_square", {chess.A4: None, chess.B8: "n"}),
            ("b6c5", "b6c5", "pawn_capture_forms_central_pair", {}),
            ("d4c5", "c3c4", pawn_escape, {chess.A4: None, chess.B6: "n"}),
            ("c8c5", "a4c5", "knight_takes_pawn_with_tempo_against_rook", {chess.B3: None, chess.B1: "R"}),
        ))

    def test_second_queue_game_rooks_and_knights_on_contested_file(self):
        knight_outpost = "knight_blocks_pawn_and_covers_rook"
        rook_retreat = "rook_retreats_from_bishop_along_contested_file"
        self.assertQueueLine("master-00002:50", (
            ("d2b1", "c2d4", knight_outpost, {chess.B3: None, chess.B1: "R"}),
            ("a8c8", "c5c8", rook_retreat, {chess.F4: None}),
            ("f4e3", "c2d4", knight_outpost, {}),
            ("c5c4", "c5c7", rook_retreat, {chess.C8: None, chess.A8: "r"}),
            ("e3d4", "c2d4", knight_outpost, {chess.D5: None}),
            ("e7c6", "e7f5", "knight_joins_rook_attack_on_bishop", {chess.C4: None, chess.C5: "r"}),
            ("b3b5", "a1a2", "rook_covers_knight_before_bishop_exchange_opens_file",
             {chess.C2: None, chess.E3: "N"}),
            ("c6d4", "c6d4", "knight_exchange_exploits_pawn_screen", {chess.C3: None}),
            ("c2d4", "c2d4", "knight_recaptures_without_opening_rook_line",
             {chess.C4: None, chess.B4: "r", chess.C8: None, chess.A8: "r"}),
            ("a4c3", "a4c3", "knight_removes_pawn_defending_rook_target", {chess.D4: None, chess.E2: "N"}),
            ("b1c3", "b1c3", "knight_captures_knight_forking_rook", {chess.B5: None, chess.B3: "R"}),
            ("c4d4", "c4d4", "rook_capture_unmasks_attack_on_knight", {chess.C8: None, chess.A8: "r"}),
        ))

    def test_second_queue_game_final_rook_and_king_shelter_tactics(self):
        self.assertQueueLine("master-00002:62", (
            ("c3e2", "c3e2", "knight_evades_rook_and_attacks_other_rook", {chess.C8: None, chess.A8: "r"}),
            ("d4a4", "d4a4", "rook_guards_pawn_and_attacks_its_opponent", {chess.A3: None}),
            ("f1e1", "h4h5", "edge_pawn_restricts_shelter_pawn", {chess.G7: None, chess.G6: "p"}),
            ("a4a3", "f8a3", "bishop_takes_pawn_under_rook_cover", {chess.C8: None, chess.D8: "r"}),
            ("a1b1", "a1a3", "rook_trades_with_invader_on_edge_file", {chess.F8: None}),
            ("f8b4", "f8b4", "pawn_backed_bishop_check_with_mate_branch", {chess.A5: None}),
            ("e1f1", "e1f1", "king_evasion_avoids_mate_and_exchange_loss", {chess.A5: None}),
            ("a3d3", "h7h5", "shelter_edge_pawn_locks_opposing_pawn", {chess.E2: None, chess.F4: "N"}),
        ))
