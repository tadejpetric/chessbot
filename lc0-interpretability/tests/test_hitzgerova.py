"""The Berlin center, knight routes and intermezzo in Hitzgerova–Carlsen."""

import chess

from dataloader import replay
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
