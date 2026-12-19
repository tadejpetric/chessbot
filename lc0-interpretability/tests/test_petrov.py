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
