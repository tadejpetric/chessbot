"""Blocked knight development, the pin on c3 and the open files it leaves."""

import chess

from dataloader import replay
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
