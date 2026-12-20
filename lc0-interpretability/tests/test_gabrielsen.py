"""Coordinating the center break and minor-piece development."""

import chess

from dataloader import replay
from rules.geometry import line_san
from tests.queue_case import QueueCase


class GabrielsenTests(QueueCase):
    def test_follow_the_accepted_c_pawn_with_a_break(self):
        board = replay("master-00026:5")
        feature = "accept_c_pawn_with_knight_restraining_center_and_c_pawn_break"
        analysis = self.assertFeature(board, "d5c4", feature, {chess.F6: None, chess.G8: "n"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "dxc4 e3 c5 Bxc4 cxd4")
        self.assertFeature(board, "d5c4", feature, {chess.B1: None, chess.D2: "N"})
        self.assertFeature(board.mirror(), "d4c5", feature)

    def test_fianchetto_keeps_answers_to_check_and_capture(self):
        board = replay("master-00026:6")
        feature = "prepare_fianchetto_with_queen_check_and_bishop_interposition"
        analysis = self.assertFeature(board, "g2g3", feature, {chess.F8: None, chess.E7: "b"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines}, {"g3 Bb4+ Bd2", "g3 dxc4 Qa4+"})
        self.assertFeature(board, "g2g3", feature, {chess.C7: None, chess.C6: "p"})
        self.assertFeature(board.mirror(), "g7g6", feature)

    def test_knight_can_join_the_bishop_or_already_be_there(self):
        board = replay("master-00026:8")
        feature = "bishop_develops_with_knight_route_to_double_pressure_on_c_pawn"
        self.assertFeature(board, "c1f4", feature, {chess.C3: None, chess.A4: "N"})
        board.set_piece_at(chess.B5, board.remove_piece_at(chess.C3))
        self.assertFeature(board, "c1f4", feature)

    def test_bishop_challenge_depends_on_its_own_chain(self):
        board = replay("master-00003:17")
        self.assertFeature(board, "c8a6", "bishop_develops_on_flank_to_offer_exchange",
                           {chess.D5: None, chess.C5: "p"})
        board = replay("master-00026:10")
        self.assertFeature(board, "b2b3", "flank_pawn_opens_bishop_and_backs_exchange",
                           {chess.B7: None, chess.B6: "p"})

    def test_develop_the_bishop_before_the_undefended_knight(self):
        board = replay("master-00026:17")
        feature = "bishop_prepares_knight_development_against_central_knight"
        analysis = self.assertFeature(board, "c8b7", feature, {chess.E5: None, chess.F3: "N"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines},
                         {"Bb7 O-O Nc6 Nxc6 Bxc6", "Nc6 Nxc6"})
        self.assertFeature(board.mirror(), "c1b2", feature)
        board.set_piece_at(chess.F3, board.remove_piece_at(chess.E5))
        self.assertFeature(board, "b8c6", "knight_develops_to_join_pawn_attack_on_center",
                           {chess.F3: None, chess.E5: "N"})

    def test_after_the_bishop_exchange_the_queen_can_cover_c6(self):
        board = replay("master-00026:19")
        feature = "bishop_attacks_outpost_keeping_other_bishop_exchange"
        analysis = self.assertFeature(board, "e7d6", feature, {chess.E5: None, chess.F3: "N"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Bd6 Bxa6 Nxa6")
        board.push_san("Bxd3")
        board.push_san("Qxd3")
        feature = "queen_attacks_outpost_and_covers_knight_development_against_guard"
        self.assertFeature(board, "d8d6", feature, {chess.B6: None, chess.B7: "p"})
        self.assertFeature(board.mirror(), "d1d3", feature)

    def test_bishop_route_becomes_available_after_the_f_pawn_moves(self):
        board = replay("master-00026:22")
        chase = "pawn_opens_bishop_and_can_capture_queen_chasing_pawn"
        analysis = self.assertFeature(board, "b2b3", chase, {chess.D3: None, chess.D1: "Q"})
        witness, = [e for e in analysis.matches if e.rule == chase]
        self.assertEqual(line_san(board, witness.lines[0]), "b3 c4 bxc4")
        route = "bishop_defends_knight_with_route_around_pawns_to_attack_other_knight"
        board.set_piece_at(chess.F3, board.remove_piece_at(chess.F2))
        analysis = self.assertFeature(board, "c1d2", route, {chess.F3: None, chess.F2: "P"})
        witness, = [e for e in analysis.matches if e.rule == route]
        self.assertEqual(dict(witness.bindings), {"via": chess.E1, "post": chess.H4})
        board = replay("master-00026:24")
        self.assertFeature(board, "c1d2", route, {chess.F4: None, chess.F2: "P"})
        self.assertFeature(board.mirror(), "c8d7", route)
        for san in ("Bd2", "Rad8", "Be1", "Qb7", "Bh4"):
            board.push_san(san)
        self.assertIn(chess.F6, board.attacks(chess.H4))

    def test_wing_gambit_uses_the_cleared_rank(self):
        board = replay("master-00004:23")
        feature = "wing_gambit_opens_diagonal_for_remaining_bishop"
        analysis = self.assertFeature(board, "b7b5", feature, {chess.C7: None, chess.C6: "p"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "b5 cxb5 Bb7")
        self.assertEqual(dict(witness.bindings)["queen_post"], chess.D5)
        self.assertFeature(board, "b7b5", feature, {chess.D8: None, chess.E7: "q"})

    def test_rook_joins_a_contested_file_with_queen_behind(self):
        board = replay("master-00026:25")
        feature = "rook_lines_up_with_queen_behind_contested_pawn_pair"
        self.assertFeature(board, "a8d8", feature, {chess.D3: None, chess.C2: "Q"})
        self.assertFeature(board, "a8d8", feature, {chess.D5: None, chess.D6: "p"})

    def test_intermediate_check_does_not_save_the_knight(self):
        board = replay("master-00026:27")
        feature = "countercapture_allows_queen_recovery_and_rook_tempo"
        # On d7 the black knight blocks its own queen's reply to Nxe7+.
        analysis = self.assertFeature(board, "d4c3", feature, {chess.F6: None, chess.D7: "n"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        lines = {line_san(board, line) for line in witness.lines}
        self.assertIn("dxc3 Nxe7+ Qxe7 Qxc3 Rac8", lines)
        self.assertIn("Qxc6 exd4", lines)
        self.assertIsNone(witness.strength)
        self.assertFeature(board, "d4c3", feature, {chess.C1: None, chess.D2: "B"})
        self.assertFeature(board.mirror(), "d5c6", feature)

    def test_pawn_fork_has_a_queen_counterattack(self):
        board = replay("master-00026:31")
        feature = "knight_with_fork_recapture_covers_bishop_challenge"
        analysis = self.assertFeature(board, "f6e4", feature, {chess.F5: None, chess.F4: "P"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines},
                         {"Ne4 Nxe4 dxe4 Qc3", "Ne4 Bg5 Nxg5"})
        self.assertFeature(board, "f6e4", feature, {chess.F3: None, chess.E3: "R"})
        self.assertFeature(board.mirror(), "f3e5", feature)
        board.remove_piece_at(chess.F5)
        self.assertFeature(board, "f6e4", feature, {chess.F4: "N"})

    def test_third_rank_rook_and_queen_have_several_resources(self):
        board = replay("master-00026:32")
        self.assertFeature(board, "d3b5", "queen_trade_relieves_double_attack_on_recapturing_knight",
                           {chess.A7: None, chess.A6: "p"})
        board.push_san("Bf4")
        feature = "bishop_attacks_center_pawn_uncovering_second_recapture_on_knight"
        analysis = self.assertFeature(board, "e7f6", feature, {chess.D4: None})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines},
                         {"Bf6 Nxe4 Rxe4", "Bf6 Nxe4 dxe4"})
        board.push_san("Bf6")
        self.assertFeature(board, "a1c1", "rook_backs_knight_with_recapture_attacking_queen",
                           {chess.C6: None, chess.B7: "q"})
