"""Regression positions from Carlsen–Fant."""

from pathlib import Path

import chess

from dataloader import replay
from predictor import Features, load_readout
from tests.queue_case import QueueCase


class FantTests(QueueCase):
    def test_third_queue_game_pins_and_kingside_pressure(self):
        self.assertQueueLine("master-00003:0", (
            ("e2e4", "d2d4", "supported_center_pawn_advance", {}),
            ("e7e6", "e7e5", "pawn_meets_opposing_center_pawn", {}),
            ("d2d4", "d2d4", "supported_center_pawn_advance", {}),
            ("d7d5", "d7d5", "pawn_meets_opposing_center_pawn", {}),
            ("b1c3", "b1c3", "knight_develops_to_contest_center_pawns", {chess.D5: None, chess.D6: "p"}),
            ("f8b4", "f8b4", "bishop_pins_knight_defending_attacked_pawn", {chess.C3: None}),
            ("e4e5", "e4e5", "pawn_advances_when_knight_defender_is_pinned", {chess.B4: None, chess.E7: "b"}),
            ("g8e7", "g8e7", "knight_clears_castling_while_avoiding_advanced_pawn", {chess.E5: None, chess.E4: "P"}),
            ("a2a3", "a2a3", "edge_pawn_challenges_bishop_pin_to_king", {chess.B2: None}),
            ("b4c3", "b4c3", "attacked_bishop_takes_pinned_knight_with_check", {chess.A3: None, chess.A2: "P"}),
            ("b2c3", "b2c3", "unrecapturable_piece_capture", {}),
            ("b7b6", "c7c5", "flank_pawn_break_on_doubled_pawn_file", {chess.C2: None}),
            ("d1g4", "d1g4", "queen_develops_against_pawn_and_corner_rook", {chess.G7: None}),
            ("e7f5", "e7g6", "knight_screens_queen_attack_under_pawn_cover", {chess.H7: None, chess.H6: "p"}),
            ("f1d3", "f1b5", "bishop_checks_to_induce_flank_pawn_block", {chess.B6: None, chess.B7: "p"}),
            ("h7h5", "h7h5", "rook_backed_edge_pawn_chases_queen_attacking_knight", {chess.F5: None, chess.E7: "n"}),
        ))

    def test_third_queue_game_queen_threats_and_center_exchanges(self):
        bishop_tempo = "queen_backs_bishop_development_against_queen"
        central_exchange = "flank_pawn_captures_to_open_doubled_pawn_file"
        self.assertQueueLine("master-00003:16", (
            ("g4h3", "g4f3", "queen_evades_pawn_and_keeps_knight_under_attack", {chess.H5: None, chess.H7: "p"}),
            ("c7c5", "c8a6", "bishop_develops_on_flank_to_offer_exchange", {chess.B6: None, chess.B7: "p"}),
            ("d3f5", "g1e2", "knight_develops_without_screening_queen_bishop", {chess.H3: None, chess.G3: "Q"}),
            ("e6f5", "e6f5", "pawn_capture_opens_bishop_cover", {chess.C8: None}),
            ("h3g3", "h3g3", "queen_switches_to_attack_shelter_and_guard_advanced_pawn", {chess.E5: None}),
            ("e8f8", "e8f8", "king_steps_off_queen_file_to_guard_pawn", {chess.G3: None, chess.F3: "Q"}),
            ("h2h4", "c1g5", bishop_tempo, {chess.D8: None, chess.E8: "q"}),
            ("b8c6", "c5d4", central_exchange, {chess.C3: None}),
            ("c1g5", "c1g5", bishop_tempo, {chess.G3: None, chess.H3: "Q"}),
            ("f7f6", "d8e8", "queen_evades_bishop_and_pins_pawn_to_king", {chess.G5: None, chess.C1: "B"}),
            ("e5f6", "g5f4", "bishop_retreat_covers_advanced_center_pawn", {chess.E5: None}),
            ("g7f6", "g7f6", "shelter_pawn_captures_intruding_pawn_under_queen_cover", {chess.G5: None, chess.C1: "B"}),
            ("g5e3", "g5e3", "bishop_retreat_covers_home_center_pawn", {chess.D4: None}),
            ("d8e7", "c5d4", central_exchange, {chess.C3: None}),
        ))

    def test_third_queue_game_rook_files_and_knight_targets(self):
        knight_attack = "queen_backs_knight_attacking_multiple_targets"
        central_exchange = "flank_pawn_captures_to_open_doubled_pawn_file"
        rook_alignment = "king_side_rook_lines_up_behind_bishop"
        knight_defense = "knight_retreats_to_guard_two_pawns"
        self.assertQueueLine("master-00003:30", (
            ("g1e2", "g1e2", "knight_develops_without_screening_queen_bishop", {chess.E3: None, chess.C1: "B"}),
            ("c8e6", "c5d4", central_exchange, {}),
            ("e1g1", "e2f4", knight_attack, {chess.G3: None, chess.H3: "Q"}),
            ("f8f7", "f8f7", "king_steps_behind_pawn_to_open_rook_lane", {chess.F6: None}),
            ("e2f4", "e2f4", knight_attack, {chess.G3: None, chess.H3: "Q"}),
            ("a8g8", "a8g8", "rook_attacks_queen_and_keeps_adjacent_rook", {chess.G3: None, chess.F3: "Q"}),
            ("g3f3", "g3f3", "queen_leaves_rook_file_and_joins_knight_pressure", {chess.H5: None}),
            ("e7d7", "c5d4", central_exchange, {}),
            ("a1d1", "f1e1", rook_alignment, {chess.E3: None, chess.C1: "B"}),
            ("c5c4", "c5d4", central_exchange, {}),
            ("f1e1", "f1e1", rook_alignment, {chess.E6: None, chess.C8: "b"}),
            ("g8g4", "c6e7", knight_defense, {chess.D5: None}),
            ("g2g3", "e3c1", "bishop_steps_clear_of_two_rook_files", {chess.D1: None, chess.A1: "R"}),
            ("f7f8", "c6e7", knight_defense, {chess.F5: None}),
        ))

    def test_third_queue_game_final_discovery_and_king_checks(self):
        board = replay("master-00003:44")
        model = load_readout(Path(__file__).resolve().parents[1] / "results" / "queue-readout.json")
        for played, expected, rule, control in (
            ("f4e6", "f4e6", "knight_check_invites_queen_onto_discovery_file", {chess.E1: None, chess.F1: "R"}),
            ("d7e6", None, None, {}),
            ("e3h6", "e3h6", "bishop_discovery_leaves_queen_en_prise", {chess.E6: None, chess.D7: "q"}),
            ("f8f7", "f8f7", "king_evades_check_and_backs_queen_off_rook_file", {chess.E1: None, chess.F1: "R"}),
            ("e1e6", "e1e6", "rook_trades_for_queen", {chess.E6: None, chess.E7: "q"}),
            ("f7e6", "f7e6", "king_takes_undefended_rook", {chess.E6: "B", chess.H6: None}),
            ("h6f4", None, None, {}),
            ("c6e7", None, None, {}),
            ("d1e1", "d1e1", "rook_checks_forcing_king_back", {chess.E6: None, chess.F7: "k"}),
            ("e6d7", "e6f7", "king_evades_rook_check_and_guards_minor_and_pawn", {chess.F6: None}),
        ):
            if expected is None:
                board.push_uci(played)
                continue
            with self.subTest(ply=board.ply()):
                analysis = self.assertFeature(board, expected, rule, control)
                features = Features.from_analysis(analysis)
                if board.ply() != 44:
                    self.assertEqual(model.predict((move.uci() for move in analysis.moves), features).best_move, expected)
                self.assertIn(rule, features.moves[expected])
                if board.ply() == 47:
                    self.assertIn("evasion_leaves_queen_to_rook", features.moves["h8h6"])
                for match in analysis.matches:
                    if match.rule != rule or match.move.uci() != expected:
                        continue
                    if rule == "bishop_discovery_leaves_queen_en_prise":
                        checked = board.copy(stack=False)
                        checked.push(match.move)
                        self.assertEqual({line[1] for line in match.lines}, set(checked.legal_moves))
            board.push_uci(played)
