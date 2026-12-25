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

    def test_deflection_and_fork_on_the_seventh_rank(self):
        board = replay("master-00026:35")
        feature = "rook_covers_fork_from_side_preserving_other_rooks_pawn_guard"
        analysis = self.assertFeature(board, "e8e7", feature, {chess.A7: None})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines},
                         {"Re7 Nc7 Rxc7 Bxc7 Qxc7", "Rac8 Nxa7"})
        self.assertFeature(board, "e8e7", feature, {chess.F4: None, chess.E3: "B"})
        self.assertFeature(board.mirror(), "e1e2", feature)

    def test_bishop_covers_the_rook_then_the_knight(self):
        board = replay("master-00026:37")
        feature = "queen_clears_rook_file_keeping_knight_and_entry_in_view"
        analysis = self.assertFeature(board, "c6d7", feature, {chess.F4: None, chess.G3: "B"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[1]), "Qxc1+ Bxc1 Rxc1+")
        self.assertFeature(board, "c6d7", feature, {chess.F3: None, chess.E3: "R"})
        self.assertFeature(board, "c6d7", feature, {chess.B5: None, chess.A3: "N"})
        self.assertEqual(dict(witness.bindings), {"knight": chess.B5, "entry": chess.C7})
        board.set_piece_at(chess.E3, board.remove_piece_at(chess.F4))
        self.assertFeature(board, "c6d7", feature)
        board = replay("master-00026:38")
        feature = "knight_attacks_rook_with_two_recaptures_on_entry_square"
        analysis = self.assertFeature(board, "b5c7", feature, {chess.F4: None, chess.E3: "B"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines},
                         {"Nc7 Rxc7 Rxc7 Qxc7 Bxc7", "Nc7 Qxc7 Rxc7 Rxc7 Bxc7"})
        self.assertFeature(board, "b5c7", feature, {chess.A8: None, chess.B8: "r"})
        self.assertFeature(board.mirror(), "b4c2", feature)

    def test_compare_rook_and_bishop_recaptures_by_following_the_queen(self):
        board = replay("master-00026:40")
        feature = "bishop_capture_uncovers_rook_guard_against_queen_raid"
        analysis = self.assertFeature(board, "f4c1", feature, {chess.E4: None})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines},
                         {"Bxc1 Qxf5 Rxf5", "Rxc1 Qxf5"})
        self.assertFeature(board, "f4c1", feature, {chess.F5: None})
        self.assertFeature(board.mirror(), "f5c8", feature)
        board = replay("master-00026:42")
        feature = "bishop_blocks_rook_with_knight_counterraid_against_rook"
        analysis = self.assertFeature(board, "c1f4", feature, {chess.C8: None})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Bf4 Qxf5 Nxa7")

    def test_pawn_recapture_can_survive_a_file_battery(self):
        feature = "knight_invites_exchange_with_pawn_recapture_securing_center"
        for ply, line in ((36, "Nc3 Nxc3 bxc3 Qxc3 Qxc3 Rxc3 Rxc3"),
                          (44, "Nc3 Nxc3 bxc3 Rxc3 Qxc3")):
            board = replay(f"master-00026:{ply}")
            analysis = self.assertFeature(board, "b5c3", feature, {chess.D3: None, chess.D1: "Q"})
            witness, = [e for e in analysis.matches if e.rule == feature]
            self.assertEqual(line_san(board, witness.lines[0]), line)

    def test_prevent_support_before_or_after_trading_queens(self):
        feature = "edge_pawn_makes_flight_preventing_support_for_advanced_pawn"
        for ply in (43, 49):
            board = replay(f"master-00026:{ply}")
            analysis = self.assertFeature(board, "h7h5", feature, {chess.F5: None})
            witness, = [e for e in analysis.matches if e.rule == feature]
            self.assertEqual(line_san(board, witness.lines[0]), "h5 g4 hxg4")
            self.assertFeature(board, "h7h5", feature, {chess.G2: None})
            self.assertFeature(board.mirror(), "h2h4", feature)

    def test_move_the_supporting_pawn_before_activating_the_king(self):
        board = replay("master-00026:50")
        feature = "support_advanced_pawn_before_king_blocks_rooks_defense"
        analysis = self.assertFeature(board, "g2g4", feature, {chess.H7: None, chess.H5: "p"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines}, {"g4 Nxf5 gxf5", "Kf2 Nxf5"})
        self.assertFeature(board, "g2g4", feature, {chess.F5: None})
        self.assertFeature(board.mirror(), "g7g5", feature)
        board.push_san("g4")
        attack = "edge_pawn_attacks_base_of_chain_under_knight_pressure"
        analysis = self.assertFeature(board, "h7h5", attack, {chess.F5: None})
        witness, = [e for e in analysis.matches if e.rule == attack]
        self.assertEqual({line_san(board, line) for line in witness.lines},
                         {"h5 h3 hxg4 hxg4", "h5 gxh5 Nxf5 Rxf5"})
        board.push_san("h6")
        self.assertFeature(board, "g1f2", "king_steps_in_front_of_rook_with_pawn_recapture_available",
                           {chess.G4: None, chess.G3: "P"})
        board.push_san("Kf2")
        analysis = self.assertFeature(board, "h6h5", attack, {chess.G4: None, chess.G3: "P"})
        witness, = [e for e in analysis.matches if e.rule == attack]
        self.assertEqual({line_san(board, line) for line in witness.lines},
                         {"h5 h3 hxg4 hxg4", "h5 gxh5 Nxf5"})

    def test_king_anticipates_the_knight_block_after_the_chase(self):
        board = replay("master-00026:54")
        feature = "king_approaches_rook_entry_and_covers_knight_interposition"
        analysis = self.assertFeature(board, "f2e2", feature, {chess.C8: None, chess.E8: "r"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Ke2 b4 Nb1 Rc2+ Nd2 Rxb2 Kd3")
        self.assertIsNone(witness.strength)
        self.assertFeature(board.mirror(), "f7e7", feature)
        board.push_san("Ra1")
        feature = "pawn_drives_knight_to_back_rank_before_rook_check"
        analysis = self.assertFeature(board, "b5b4", feature, {chess.C8: None, chess.E8: "r"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines},
                         {"b4 Nb1 Rc2+ Nd2", "b4 Nb5 Nxb5", "b4 Nc4 dxc4 bxc4 Rxc4", "b4 Nc2 Rxc2+"})

    def test_closing_the_last_escape_changes_the_move_order(self):
        board = replay("master-00026:58")
        self.assertFeature(board, "b1d2", "knight_blocks_rook_check_before_pawn_control_confines_it",
                           {chess.B4: None, chess.B5: "p"})
        board.push_san("Kf3")
        feature = "knight_joins_rook_to_cut_off_last_safe_jumping_square"
        analysis = self.assertFeature(board, "d6e4", feature, {chess.B1: None, chess.D2: "N"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertIn("Ne4 Nd2 Nxd2+ Bxd2 Rxd2", {line_san(board, line) for line in witness.lines})
        self.assertEqual(len(witness.lines), 3)
        self.assertFeature(board.mirror(), "d3e5", feature)
        board.push_san("Rxb2")
        self.assertFeature(board, "b1d2", "knight_leaves_rook_attack_by_only_safe_jump_under_bishop_cover",
                           {chess.B2: None, chess.C2: "r"})

    def test_knight_capture_checks_and_keeps_bishop_recapture(self):
        board = replay("master-00026:61")
        feature = "knight_joins_bishop_threatening_pawn_capture_with_check"
        analysis = self.assertFeature(board, "d6b5", feature, {chess.F3: None, chess.G3: "K"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Nb5 Rxa6 Nxd4+ Bxd4 Bxd4")
        board.push_san("Nb5")
        board.push_san("Rxa6")
        self.assertFeature(board, "b5d4", "knight_takes_pawn_with_check_and_bishop_recapture",
                           {chess.F3: None, chess.G3: "K"})

    def test_knight_retreat_covers_blockade_and_changes_rook_target(self):
        board = replay("master-00026:66")
        feature = "knight_escapes_double_attack_supporting_blockade_exchange"
        analysis = self.assertFeature(board, "d2f3", feature, {chess.B2: None})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Nf3 Nd4 Bxd4 Bxd4 Nxd4")
        for ply in (67, 69):
            board = replay(f"master-00026:{ply}")
            self.assertFeature(board, "b2e2", "rook_attacks_loose_bishop_beside_knight_screening_king",
                               {chess.F3: None})

    def test_attack_keeps_the_pawn_break_supported(self):
        board = replay("master-00026:68")
        feature = "edge_pawn_prepares_supported_break_against_bishop"
        analysis = self.assertFeature(board, "h2h4", feature, {chess.G4: None})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines}, {"h4 Bxh4+ Kxh4", "h4 Bxh4+ Nxh4"})
        self.assertFeature(board.mirror(), "h7h5", feature)
        board.push_san("h4")
        board.push_san("d4")
        self.assertFeature(board, "e3f4", "bishop_escapes_pawn_keeping_support_for_break",
                           {chess.D4: None, chess.D5: "p"})
        board = replay("master-00026:76")
        self.assertFeature(board, "g4g5", "pawn_chases_bishop_with_edge_pawn_recapture", {chess.H4: None})

    def test_knight_check_and_rook_entry_change_the_passer_guard(self):
        board = replay("master-00026:72")
        feature = "rook_evades_knight_behind_passer_whose_guard_can_invade"
        analysis = self.assertFeature(board, "a6b6", feature, {chess.B4: None})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Rb6 b3 g5 Ne4+ Kh3 Rf2 Rxb3")
        self.assertIsNone(witness.strength)
        self.assertFeature(board.mirror(), "a3b3", feature)
        board.push_san("Ra7")
        feature = "knight_check_forces_king_away_and_supports_rook_attack_on_minors"
        analysis = self.assertFeature(board, "c5e4", feature, {chess.F3: None})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Ne4+ Kh3 Rf2 Ne5 Rxf4")
        # Moving the pawn gives the checked king an extra flight to g4.
        self.assertFeature(board, "c5e4", feature, {chess.G4: None, chess.G5: "P"})

    def test_rook_stays_beyond_the_kings_reach_during_two_checks(self):
        board = replay("master-00026:79")
        feature = "rook_retreat_keeps_bishop_target_through_knight_checks"
        analysis = self.assertFeature(board, "f3f1", feature, {chess.E4: None, chess.C5: "n"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertIn("Rf1 gxf6 Nxf6+ Kg3 Nh5+ Kg2 Rxf4", {line_san(board, line) for line in witness.lines})
        self.assertFeature(board.mirror(), "f6f8", feature)
        for move in ("Rf2", "gxf6", "Nxf6+", "Kg3", "Nh5+", "Kxf2"):
            board.push_san(move)
        self.assertFalse(board.pieces(chess.ROOK, chess.BLACK))
        board = replay("master-00026:81")
        self.assertFeature(board, "h6g5", "pawn_saves_bishop_and_starts_knight_backed_bishop_exchange",
                           {chess.E4: None})
