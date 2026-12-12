"""Pawn chains, tempo and back-rank deflections in Carlsen–Hole."""

import chess

from dataloader import replay
from rules.geometry import line_san, play
from tests.queue_case import QueueCase


class HoleTests(QueueCase):
    def test_bishop_develops_before_pawn_closes_diagonal(self):
        self.assertFeature(replay("master-00019:4"), "e4e5",
                           "e_pawn_advances_against_d_pawn_with_c_pawn_support",
                           {chess.C6: None, chess.C7: "p"})
        self.assertFeature(replay("master-00019:5"), "c8f5",
                           "queen_bishop_develops_before_e_pawn_closes_diagonal",
                           {chess.E7: None, chess.E6: "p"})
        self.assertFeature(replay("master-00019:7"), "e7e6",
                           "e_pawn_backs_developed_bishop_and_d_pawn_against_advance",
                           {chess.F5: None, chess.C8: "b"})

    def test_b_pawn_support_changes_preferred_c_pawn_advance(self):
        self.assertFeature(replay("master-00019:12"), "c2c3",
                           "c_pawn_extends_advanced_chain_against_king_knight_development",
                           {chess.B2: None, chess.B3: "P"})
        board = replay("master-00019:14")
        feature = "b_pawn_supports_c_pawn_break_beside_advanced_chain"
        analysis = self.assertFeature(board, "c2c4", feature, {chess.B3: None, chess.B2: "P"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "c4 dxc4 bxc4")
        self.assertFeature(board.mirror(), "c7c5", feature)

    def test_clear_retreat_before_the_g_pawn_chase(self):
        self.assertFeature(replay("master-00019:20"), "f3e1",
                           "knight_retreat_opens_bishop_diagonal_for_g_pawn_chase",
                           {chess.G6: None, chess.E7: "n"})
        self.assertFeature(replay("master-00019:24"), "g2g4",
                           "g_pawn_chases_bishop_with_knight_obstructing_retreat",
                           {chess.G6: None, chess.E7: "n"})
        self.assertFeature(replay("master-00019:25"), "g6e7",
                           "knight_returns_to_clear_bishop_retreat_before_g_pawn_chase",
                           {chess.E1: None, chess.F3: "N"})

    def test_bishop_keeps_defending_knight_instead_of_grabbing_other_knight(self):
        board = replay("master-00019:26")
        feature = "bishop_evades_knight_without_diverting_guard_of_other_knight"
        queen_edit = {chess.A5: None, chess.D8: "q"}
        analysis = self.assertFeature(board, "e2g4", feature, queen_edit)
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines}, {"Bxf4 Bxc3", "Bg4 Bxg4 Qxg4"})
        self.assertFeature(board.mirror(), "e7g5", feature)
        board.push_uci("d2f4")
        self.assertFeature(board, "b4c3", "bishop_wins_knight_with_queen_answer_to_rook_recapture", queen_edit)

    def test_queen_coverage_during_knight_chase(self):
        self.assertQueueLine("master-00019:47", [
            ("g6h4", "g6h4", "knight_evades_edge_pawn_attacking_rook_with_queen_answer",
             {chess.D8: None, chess.A5: "q"}),
            ("f3f4", "f3f4", "rook_escapes_edge_knight_joining_queen_against_it",
             {chess.D8: None, chess.A5: "q"}),
            ("h4f5", "h4f5", "knight_evades_rook_forking_queen_and_bishop_under_pawn_cover",
             {chess.E6: None, chess.E7: "p"}),
            (None, "g3f3", "queen_escapes_fork_guarding_bishop_and_rook_attacking_knight",
             {chess.E3: None, chess.D2: "B"}),
        ])

    def test_mating_square_and_pinned_pawn(self):
        root = replay("master-00019:64")
        self.assertFeature(root, "e6g6", "pawn_backed_queen_trade_prevents_rook_supported_mate",
                           {chess.H5: None, chess.H4: "P"})
        root.push_uci("e6h3")
        feature = "rook_attacks_queen_on_square_covered_by_pinned_pawn"
        analysis = self.assertFeature(root, "f2f3", feature, {chess.G5: None, chess.D8: "q"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        front = play(root, witness.move)
        rear = play(root, chess.Move.from_uci("f8f3"))
        for check in ("b7b8", "h3c8"):
            self.assertTrue(rear.gives_check(rear.parse_uci(check)))
            self.assertFalse(front.gives_check(front.parse_uci(check)))
        for move in witness.lines[0]:
            root.push(move)
        self.assertTrue(root.is_pinned(chess.WHITE, chess.G2))
        self.assertNotIn(chess.Move.from_uci("g2f3"), root.legal_moves)

    def test_rook_check_opens_a_different_deflection_after_each_reply(self):
        root = replay("master-00019:69")
        feature = "rook_check_leaves_queen_capture_or_back_rank_deflection_after_every_reply"
        analysis = self.assertFeature(root, "f2f1", feature, {chess.B1: None, chess.B7: "R"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line[1] for line in witness.lines}, set(play(root, witness.move).legal_moves))
        self.assertEqual({line_san(root, line) for line in witness.lines},
                         {"Rf1+ Kh2 Qxe3 Rxe3 Rxb1", "Rf1+ Rxf1 Qxe3+"})
        self.assertFeature(root.mirror(), "f7f8", feature)
        self.assertQueueLine("master-00019:69", [
            ("f2f1", "f2f1", feature, None),
            ("g1h2", "g1h2", "king_evades_rook_check_preserving_rook_defense_of_queen", None),
            (None, "d4e3", "queen_trade_deflects_rook_covering_other_rook_on_back_rank",
             {chess.B1: None, chess.B7: "R"}),
        ])
