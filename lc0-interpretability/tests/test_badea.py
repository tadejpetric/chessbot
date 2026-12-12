"""Contested central captures and the kingside attack in Badea–Carlsen."""

import chess

from dataloader import replay
from rules.geometry import exchange_on, play
from tests.queue_case import QueueCase


class BadeaTests(QueueCase):
    def test_final_defender_changes_center_exchange(self):
        lost = "knight_capture_loses_material_in_center_exchange"
        kept = "knight_capture_keeps_pawn_gain_through_center_exchange"
        board = replay("master-00017:19")
        self.assertFeature(board, "f6e4", lost, {chess.E1: None, chess.F1: "R"})
        self.assertFeature(board.mirror(), "f3e5", lost)
        self.assertFeature(board, "f6e4", "another_defender_can_take_recapturing_bishop")
        self.assertFeature(replay("master-00007:45"), "c6e5", "knight_takes_center_pawn_with_rook_recapture")
        for ply, start, end in [(19, chess.E1, chess.F1), (37, chess.E1, chess.A1), (37, chess.G2, chess.F1)]:
            with self.subTest(ply=ply, start=start):
                root = replay(f"master-00017:{ply}")
                self.assertFeature(root, "f6e4", lost)
                child = play(root, root.parse_uci("f6e4"))
                self.assertEqual(exchange_on(child, chess.E4)[0], 3)
                root.set_piece_at(end, root.remove_piece_at(start))
                self.assertTrue(root.is_valid())
                self.assertFeature(root, "f6e4", kept)
                child = play(root, root.parse_uci("f6e4"))
                value, line = exchange_on(child, chess.E4)
                self.assertEqual(value, 0)
                self.assertEqual(len(line), 2 if ply == 19 else 4)

    def test_pawn_capture_keeps_rook_file_closed(self):
        self.assertFeature(replay("master-00017:42"), "c4d5",
                           "pawn_takes_bishop_preserving_screen_against_checking_rook_capture",
                           {chess.E1: None, chess.F1: "R"})
        self.assertFeature(replay("master-00017:44"), "f2e1",
                           "bishop_takes_checking_rook_with_queen_behind_exchange",
                           {chess.D1: None, chess.C2: "Q"})

    def test_every_answer_to_knight_fork_loses_a_heavy_piece(self):
        board = replay("master-00017:47")
        feature = "knight_fork_forces_capture_of_queen_or_rook"
        analysis = self.assertFeature(board, "c5d3", feature, {chess.E1: None, chess.D1: "Q"})
        proof, = [e for e in analysis.matches if e.rule == feature]
        child = play(board, proof.move)
        self.assertEqual({reply for _, reply, _ in proof.lines}, set(child.legal_moves))
        for _, reply, capture in proof.lines:
            self.assertEqual(capture.from_square, chess.D3)
            self.assertIn(play(child, reply).piece_type_at(capture.to_square), (chess.QUEEN, chess.ROOK))
        self.assertFeature(board.mirror(), "c4d6", feature)

    def test_counterattack_before_recapture(self):
        feature = "pawn_counterattacks_knight_before_queen_takes_other_knight"
        board = replay("master-00017:50")
        analysis = self.assertFeature(board, "g4g5", feature, {chess.H2: None, chess.H3: "P"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        lines = [tuple(map(str, line)) for line in witness.lines]
        self.assertIn(("d1c1", "f6g4"), lines)
        self.assertIn(("g4g5", "f6d7", "d1c1"), lines)
        self.assertFeature(board.mirror(), "g5g4", feature)

    def test_pawn_exchange_by_the_king(self):
        self.assertQueueLine("master-00017:52", [
            ("g5f6", "g5f6", "pawn_takes_knight_with_queen_check_if_shelter_pawn_recaptures",
             {chess.D1: None, chess.D2: "Q"}),
            ("a2b4", "g7g6", "g_pawn_frees_bishop_and_covers_both_knight_entries",
             {chess.F8: None, chess.E7: "b"}),
            ("f6g7", "f6g7", "pawn_takes_shelter_pawn_attacking_piece_on_promotion_rank",
             {chess.F8: None, chess.E7: "b"}),
            (None, "f8g7", "bishop_takes_promotion_threat_avoiding_checks_after_king_capture", None),
        ])

    def test_intercept_the_mate_and_offer_a_queen_exchange(self):
        self.assertFeature(replay("master-00017:63"), "g7e5",
                           "bishop_retreats_under_pawn_cover_preventing_queen_knight_mate",
                           {chess.D6: None, chess.C6: "p"})
        self.assertQueueLine("master-00017:66", [
            ("h5f6", "h5f6", "knight_attacks_queen_and_shelter_pawn_with_checking_recapture",
             {chess.G8: None, chess.D8: "q"}),
            (None, "g8g6", "queen_evades_knight_counterattacking_queen_and_guarding_shelter",
             {chess.F5: None, chess.G4: "Q"}),
        ])
