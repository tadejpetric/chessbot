"""Pawn forks, en passant and discovered attacks in Aarefjord–Carlsen."""

import chess

from dataloader import replay
from rules import analyze
from tests.queue_case import QueueCase


class AarefjordTests(QueueCase):
    def test_knight_draws_the_other_knight_into_a_fork(self):
        board = replay("master-00015:7")
        feature = "knight_takes_center_pawn_drawing_knight_into_pawn_fork"
        analysis = self.assertFeature(board, "f6e4", feature, {chess.C4: None, chess.B3: "B"})
        self.assertFeature(board.mirror(), "f3e5", feature)
        line, = next(m.lines for m in analysis.matches if m.rule == feature)
        self.assertEqual([m.uci() for m in line], ["f6e4", "c3e4", "d7d5", "c4d5", "d8d5"])
        for move in line[:2]:
            board.push(move)
        self.assertFeature(board, "d7d5", "double_pawn_push_forks_knight_and_bishop_under_queen_cover",
                           {chess.D8: None})

    def test_defender_beyond_the_knight_exchange(self):
        board = replay("master-00015:20")
        feature = "second_defender_can_take_recapturing_queen"
        analysis = self.assertFeature(board, "f3e5", feature, {chess.F6: None, chess.E7: "b"})
        recapture = "knight_takes_center_pawn_with_queen_recapture"
        self.assertFalse(any(m.rule == recapture and m.move.uci() == "f3e5" for m in analysis.matches))
        board.set_piece_at(chess.E7, board.remove_piece_at(chess.F6))
        self.assertFeature(board, "f3e5", recapture)

    def test_bishop_can_answer_en_passant_only_while_diagonal_is_blocked(self):
        feature = "h_pawn_attacks_queen_with_bishop_answer_to_en_passant"
        for ply, control in [(45, {chess.D2: None, chess.F3: "N"}), (49, {chess.E3: None, chess.E2: "R"})]:
            with self.subTest(ply=ply):
                locator = f"master-00015:{ply}"
                self.assertQueueLine(locator, [(None, "h7h5", feature, control)])
                board = replay(locator)
                self.assertFeature(board.mirror(), "h2h4", feature)
                line, = next(m.lines for m in analyze(board).matches if m.rule == feature)
                self.assertEqual([m.uci() for m in line], ["h7h5", "g5h6", "g7h6"])
                board.push(line[0])
                self.assertTrue(board.is_en_passant(line[1]))
        open_diagonal = replay("master-00015:43")
        self.assertFalse(any(m.rule == feature for m in analyze(open_diagonal).matches))
        open_diagonal.set_piece_at(chess.D2, open_diagonal.remove_piece_at(chess.F3))
        self.assertFeature(open_diagonal, "h7h5", feature)

    def test_knight_clears_the_e_file_with_check(self):
        self.assertQueueLine("master-00015:54", [
            (None, "e4f6", "knight_checks_clearing_rook_attack_with_pawn_tempo",
             {chess.B2: None, chess.C1: "B"}),
        ])

    def test_revealed_queen_is_poisoned_after_the_rook_recaptures(self):
        board = replay("master-00015:62")
        analysis = self.assertFeature(board, "e5e8", "rook_check_uncovers_bishop_attack_on_queen",
                                      {chess.B2: None, chess.C1: "B"})
        warning = next(m for m in analysis.matches if m.rule == "taking_revealed_queen_can_allow_mate")
        self.assertIsNone(warning.move)
        line, = warning.lines
        self.assertEqual([m.uci() for m in line], ["e5e8", "d8e8", "b2f6", "e8e1"])
        for move in line:
            self.assertIn(move, board.legal_moves)
            board.push(move)
        self.assertTrue(board.is_checkmate())

    def test_bishop_backs_rook_challenge(self):
        for ply in (68, 70):
            self.assertQueueLine(f"master-00015:{ply}", [
                (None, "g5e5", "rook_offers_central_exchange_with_bishop_recapture",
                 {chess.B2: None, chess.C1: "B"}),
            ])

    def test_supported_pawn_blockade_works_in_and_out_of_check(self):
        for ply in (75, 77):
            board = replay(f"master-00015:{ply}")
            self.assertEqual(board.is_check(), ply == 75)
            self.assertFeature(board, "c7c5", "guarded_double_push_blockades_pawn_under_pressure",
                               {chess.B6: None, chess.B5: "p"})

    def test_bishop_forces_the_king_into_a_skewer_it_could_avoid_a_move_earlier(self):
        for ply, move, feature, escapes in [
            (102, "d3d4", "king_takes_pawn_into_forced_rook_skewer", {"d4e4", "d4e3", "d4c3"}),
            (103, "h5g6", "bishop_check_draws_king_into_rook_skewer", {"d4e3", "d4c3"}),
            (105, "h2d2", "rook_check_skewers_heavy_piece_after_every_evasion", {"d4e3", "d4c3"}),
        ]:
            with self.subTest(ply=ply):
                board = replay(f"master-00015:{ply}")
                analysis = self.assertFeature(board, move, feature, {chess.D7: None, chess.E7: "R"})
                proof = next(m for m in analysis.matches if m.rule == feature)
                self.assertEqual({line[-2].uci() for line in proof.lines}, escapes)
                for line in proof.lines:
                    self.assertEqual([line[-3].uci(), line[-1].uci()], ["h2d2", "d2d7"])
        self.assertFeature(replay("master-00015:103").mirror(), "h4g3",
                           "bishop_check_draws_king_into_rook_skewer")

    def test_rook_skewer_fails_if_a_piece_can_block(self):
        board = replay("master-00015:105")
        # A bishop on e4 can block on d3 after the check.
        self.assertFeature(board, "h2d2", "rook_check_skewers_heavy_piece_after_every_evasion",
                           {chess.A3: None, chess.E4: "B"})
