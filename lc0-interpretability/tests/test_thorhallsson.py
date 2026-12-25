"""Development, recapture tactics and the queen ending in Carlsen–Thorhallsson."""

from pathlib import Path

import chess

from dataloader import replay
from predictor import Features, load_readout
from rules import analyze
from rules.geometry import line_san
from tests.queue_case import QueueCase


class ThorhallssonTests(QueueCase):
    def test_prepare_the_contested_center_push_before_knight_development(self):
        board = replay("master-00027:3")
        feature = "c_pawn_prepares_contested_d_pawn_advance_before_knight_development"
        analysis = self.assertFeature(board, "c7c6", feature, {chess.C4: None, chess.C2: "P"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "c6 e3 d5 cxd5 cxd5")
        self.assertFeature(board, "c7c6", feature, {chess.C8: None})
        self.assertFeature(board, "c7c6", feature, {chess.B1: None, chess.C3: "N"})
        self.assertFeature(board, "c7c6", feature, {chess.G1: None, chess.F3: "N"})
        self.assertFeature(board.mirror(), "c2c3", feature)

    def test_avoid_a_rim_jump_the_pawn_can_meet_with_tempo(self):
        feature = "flank_knight_threatens_undefended_pawn"
        board = replay("master-00027:6")
        board.set_piece_at(chess.B4, chess.Piece.from_symbol("P"))
        self.assertFeature(board, "b1a3", feature, {chess.B4: None})

    def test_keep_bishop_recapture_without_losing_the_center_pawn(self):
        board = replay("master-00027:8")
        feature = "short_push_frees_bishop_avoiding_loss_on_double_push"
        analysis = self.assertFeature(board, "e2e3", feature, {chess.F1: None})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines}, {"e3 axb5 Bxb5", "e4 Nxe4"})
        self.assertFeature(board, "e2e3", feature, {chess.F6: None, chess.G8: "n"})
        self.assertFeature(board, "e2e3", feature, {chess.F2: None, chess.F3: "P"})
        self.assertFeature(board.mirror(), "e7e6", feature)
        board.push_san("f3")
        self.assertFeature(board, "a6b5", "edge_pawn_wins_pawn_opening_rook_line_to_enemy_pawn",
                           {chess.F3: None, chess.F2: "P", chess.E2: None, chess.E3: "P"})
        board.push_san("axb5")
        feature = "double_push_links_flank_pawn_to_advanced_center_pawn"
        analysis = self.assertFeature(board, "e2e4", feature, {chess.F3: None, chess.F2: "P"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "e4 Nxe4 fxe4")

    def test_a_central_knight_route_can_replace_the_rim_jump(self):
        board = replay("master-00007:23")
        self.assertFeature(board, "g8h6", "knight_develops_around_f_pawn", {chess.E7: None})

    def test_supported_wing_pawn_takes_away_both_exits(self):
        feature = "supported_pawn_push_denies_both_third_rank_knight_exits"
        for ply in (11, 13, 15):
            board = replay(f"master-00027:{ply}")
            analysis = self.assertFeature(board, "b5b4", feature, {chess.B1: None})
            witness, = [e for e in analysis.matches if e.rule == feature]
            self.assertEqual({line_san(board, line) for line in witness.lines},
                             {"b4 Nc3 bxc3", "b4 Na3 bxa3"})
            self.assertFeature(board, "b5b4", feature, {chess.C5: None, chess.C6: "p"})

    def test_development_can_invite_a_pawn_chase_with_tempo(self):
        feature = "develop_knight_with_bishop_backed_queen_attack_after_chase"
        for ply in (14, 16):
            board = replay(f"master-00027:{ply}")
            analysis = self.assertFeature(board, "b1a3", feature, {chess.B6: None, chess.D8: "q"})
            witness, = [e for e in analysis.matches if e.rule == feature]
            self.assertEqual(line_san(board, witness.lines[0]), "Na3 b4 Nc4")
            self.assertFeature(board, "b1a3", feature, {chess.F1: None})
            self.assertFeature(board, "b1a3", feature, {chess.B5: None})
            self.assertFeature(board.mirror(), "b8a6", feature)

    def test_queen_escape_balances_both_pawns(self):
        feature = "queen_evades_knight_holding_wing_pawn_and_pressuring_center"
        board = replay("master-00027:19")
        self.assertFeature(board, "b6b7", feature, {chess.B8: None, chess.C6: "n"})
        self.assertFeature(board, "b6b7", feature, {chess.D5: None, chess.D4: "P"})
        self.assertFeature(board, "b6b7", feature, {chess.C5: None})
        self.assertFeature(board, "b6b7", feature, {chess.C4: None})

    def test_defender_reaches_the_end_of_the_pawn_exchange(self):
        board = replay("master-00027:22")
        feature = "knight_leaves_bishop_attack_to_save_center_pawn"
        analysis = self.assertFeature(board, "c4e3", feature, {chess.A6: None, chess.C8: "b"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Ne3 exd5 Nxd5 Nxd5 Qxd5")
        self.assertFeature(board, "c4e3", feature, {chess.E4: None, chess.B3: None})

    def test_either_heavy_piece_can_give_the_discovered_check(self):
        board = replay("master-00027:23")
        feature = "develop_bishop_to_screen_discovered_recapture_check"
        analysis = self.assertFeature(board, "f8e7", feature, {chess.E3: None, chess.B3: "Q"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines}, {"Be7", "exd5 exd5+"})
        board.set_piece_at(chess.E3, chess.Piece(chess.ROOK, chess.WHITE))
        self.assertFeature(board, "f8e7", feature, {chess.E3: "B"})
        self.assertFeature(board.mirror(), "f1e2", feature)

    def test_bishop_battery_meets_the_pawn_chase(self):
        board = replay("master-00027:25")
        feature = "develop_bishop_with_queen_behind_to_meet_knight_chase"
        analysis = self.assertFeature(board, "f8d6", feature, {chess.C7: None, chess.D8: "q"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Bd6 e5 Bxe5")
        self.assertFeature(board, "f8d6", feature, {chess.F6: None, chess.G8: "n"})

    def test_castling_rook_does_not_save_a_knight_from_a_pawn(self):
        feature = "castle_connects_rook_to_minor_on_half_open_f_file"
        board = replay("master-00027:29")
        board.set_piece_at(chess.E5, None)
        board.set_piece_at(chess.E4, chess.Piece(chess.PAWN, chess.WHITE))
        self.assertFeature(board, "e8g8", feature, {chess.E4: None, chess.E5: "P"})

    def test_exchange_can_give_the_pawn_back_with_check(self):
        board = replay("master-00027:32")
        feature = "queen_recapture_allows_recovery_of_center_pawn_with_check"
        analysis = self.assertFeature(board, "c4d5", feature, {chess.C6: None, chess.B8: "n"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Bxd5 exd5 Qxd5 Qxe5+ Qxe5 Nxe5")
        self.assertFeature(board, "c4d5", feature, {chess.C7: None, chess.B7: "q"})
        self.assertFeature(board, "c4d5", feature, {chess.E6: None})

    def test_trade_draws_queen_away_from_other_knight(self):
        feature = "knight_takes_bishop_drawing_queen_off_second_knight"
        for ply in (35, 39):
            board = replay(f"master-00027:{ply}")
            self.assertFeature(board, "b6c4", feature, {chess.C6: None, chess.B8: "n"})
            self.assertFeature(board, "b6c4", feature, {chess.C5: None})
        # The queen need not retake at once if a rook can be taken with check.
        self.assertFeature(replay("master-00027:37"), "b6c4", "leave_more_valuable_piece_exposed")

    def test_choose_the_rook_recapture_before_invasion(self):
        feature = "trade_rooks_before_knight_supported_invasion"
        board = replay("master-00027:36")
        analysis = self.assertFeature(board, "a1a3", feature, {chess.B6: None})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines}, {"Rxa3 Rxa3 bxa3", "bxa3 Ra4"})
        self.assertFeature(board, "a1a3", feature, {chess.C5: None})
        self.assertFeature(board.mirror(), "a8a6", feature)

    def test_cutting_the_queens_guard_with_a_knight(self):
        board = replay("master-00027:46")
        feature = "rook_guards_edge_pawn_before_knight_cuts_queen_defense"
        analysis = self.assertFeature(board, "f1a1", feature, {chess.C6: None, chess.B8: "n"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines},
                         {"Ra1", "a4 Nb4 Bxb4 cxb4+", "a4 Nb4 Ra1 Nd5"})
        self.assertFeature(board, "f1a1", feature, {chess.C3: None, chess.D2: "B"})
        self.assertFeature(board.mirror(), "f8a8", feature)

    def test_rook_pressure_against_a_queen_defended_pawn(self):
        board = replay("master-00027:47")
        feature = "rook_backs_edge_queen_keeping_pawn_guard_against_rook"
        analysis = self.assertFeature(board, "f8a8", feature, {chess.C3: None, chess.D2: "B"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines}, {"Ra8", "Qxa3 Rxd7"})
        board.push_san("Rb8")
        feature = "short_edge_push_creates_exit_from_screened_queen_diagonal"
        self.assertFeature(board, "h2h3", feature, {chess.D1: None, chess.F1: "R"})
        self.assertFeature(board, "h2h3", feature, {chess.C6: None})

    def test_rook_offer_requires_recovery_against_every_evasion(self):
        board = replay("master-00027:54")
        feature = "rook_removes_pawn_guard_then_queen_checks_to_recover_rook"
        analysis = self.assertFeature(board, "d1d7", feature, {chess.C6: None, chess.B8: "n"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines},
                         {f"Rxd7 Rxd7 Qxe6+ {king} Qxd7" for king in ("Kf8", "Kg7", "Kh7", "Kh8")})
        self.assertFeature(board.mirror(), "d8d2", feature)
        # Without the bishop, the rook itself can block the check.
        self.assertFeature(board, "d1d7", feature, {chess.E7: None})
        board.remove_piece_at(chess.E7)
        for san in ("Rxd7", "Rxd7", "Qxe6+", "Rf7"):
            board.push_san(san)

    def test_exchange_king_cover_first_when_rook_can_still_take(self):
        board = replay("master-00027:52")
        feature = "trade_attacked_pawn_before_rook_offer_with_queen_check"
        self.assertFeature(board, "h5g6", feature, {chess.B7: None, chess.B8: "r"})
        self.assertFeature(board, "h5g6", feature, {chess.H7: None})

    def test_evasion_protects_the_piece_beside_the_forked_rook(self):
        board = replay("master-00027:57")
        feature = "king_guards_minor_avoiding_pin_after_queen_takes_rook"
        analysis = self.assertFeature(board, "g8f8", feature, {chess.D7: None, chess.B7: "r"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        for escape, take in witness.lines:
            child = board.copy()
            child.push(escape)
            child.push(take)
            self.assertEqual(child.is_pinned(chess.BLACK, chess.E7), escape != witness.move)

    def test_pawn_loss_is_not_a_second_queen_check(self):
        board = replay("master-00027:62")
        feature = "avoid_another_queen_check_on_pawn_loss"
        analysis = self.assertFeature(board, "g1f1", feature, {chess.F4: None, chess.F5: "P"})
        witness, = [e for e in analysis.matches if e.move.uci() == "g1f1" and e.rule == feature]
        self.assertEqual([line_san(board, line) for line in witness.lines], ["Kf1 Qxf4", "Kh2 Qxf4+"])
        board.push_san("Kf1")
        self.assertFeature(board, "e3f4", "queen_takes_free_pawn_pinning_minor", {chess.F1: None, chess.H1: "K"})

    def test_loose_bishop_can_be_covered_without_the_pin(self):
        board = replay("master-00027:65")
        feature = "king_covers_loose_minor_without_queen_pin"
        analysis = self.assertFeature(board, "g7f8", feature, {chess.B7: None, chess.C6: "Q"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual([line_san(board, line) for line in witness.lines], ["Kf8 Qxe7+ Kxe7", "Kf7"])

    def test_passer_frees_the_diagonal_to_check_either_king_step(self):
        board = replay("master-00027:71")
        feature = "passer_clears_queen_checks_on_sixth_rank_advance"
        analysis = self.assertFeature(board, "c4c3", feature, {chess.E6: None, chess.E8: "q"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines}, {"c3 Kf2 Qa2+", "c3 Ke2 Qa2+"})
        self.assertFeature(board.mirror(), "c5c6", feature)

    def test_king_can_retake_after_the_passer_checks(self):
        board = replay("master-00027:72")
        feature = "king_approaches_queen_exchange_on_checking_passer"
        analysis = self.assertFeature(board, "f1e2", feature, {chess.C3: None})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Ke2 Qa2+ Kd1 c2+ Qxc2 Qxc2+ Kxc2")
        self.assertFeature(board.mirror(), "f8e7", feature)

    def test_escape_keeps_the_knight_free_to_uncover_the_queen(self):
        board = replay("master-00027:74")
        feature = "king_escapes_pin_preserving_knight_discovery"
        analysis = self.assertFeature(board, "f1e1", feature, {chess.E7: None})
        witness, = [e for e in analysis.matches if e.rule == feature]
        after = board.copy()
        for san in ("Ke1", "Bc5", "Nf5+"):
            after.push_san(san)
        self.assertEqual({line[3] for line in witness.lines if len(line) == 5}, set(after.legal_moves))
        self.assertIn("Ke1 Bc5 Nf5+ gxf5 Qxc4", [line_san(board, line) for line in witness.lines])
        for escape, pin in (line for line in witness.lines if len(line) == 2):
            pinned = board.copy()
            pinned.push(escape)
            pinned.push(pin)
            self.assertTrue(pinned.is_pinned(chess.WHITE, chess.D4))
        self.assertFeature(board.mirror(), "f8e8", feature)

    def test_prophylaxis_reverses_the_discovery_and_avoids_pawn_check(self):
        board = replay("master-00027:75")
        feature = "avoid_knight_discovery_and_pawn_checks_with_guard"
        analysis = self.assertFeature(board, "g7h7", feature, {chess.E4: None, chess.B7: "Q"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Kh7 Nf5 Qxe4+")
        board.push_san("Kf7")
        board.push_san("e6+")
        self.assertTrue(board.is_check())

    def test_guarded_blockade_stops_a_queen_fork(self):
        board = replay("master-00027:76")
        feature = "guarded_blockade_cuts_off_pawn_supported_queen_fork"
        analysis = self.assertFeature(board, "d4c2", feature, {chess.C3: None, chess.B3: "p"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertIn("Qf3 Qd2+ Kf1 Qxd4", [line_san(board, line) for line in witness.lines])
        self.assertFeature(board, "d4c2", feature, {chess.A2: None})
        self.assertFeature(board.mirror(), "d5c7", feature)
        board.push_san("Nc2")
        self.assertNotIn(chess.Move.from_uci("a2d2"), board.legal_moves)

    def test_bishop_covers_the_blockading_knights_exits(self):
        board = replay("master-00027:83")
        feature = "bishop_covers_exits_of_blockading_knight"
        analysis = self.assertFeature(board, "e7c5", feature, {chess.C2: None, chess.D4: "N"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines},
                         {"Bc5 Nd4 Bxd4 Qxd4 c2", "Bc5 Ne3 Bxe3 Qxe3 c2", "Bc5 Nb4 Bxb4 Qxb4 c2"})
        self.assertFeature(board.mirror(), "e2c4", feature)

    def test_bishop_followup_changes_which_king_square_is_safe(self):
        feature = "queen_check_escape_avoids_bishop_followup"
        for ply, escape, control, alternative in (
            (78, "e1e2", chess.E7, "Kf2 Bc5+"),
            (90, "f3g4", chess.C5, "Kg3 Bf2+"),
        ):
            board = replay(f"master-00027:{ply}")
            analysis = self.assertFeature(board, escape, feature, {control: None})
            witness, = [e for e in analysis.matches if e.move.uci() == escape and e.rule == feature]
            self.assertIn(alternative, [line_san(board, line) for line in witness.lines])

    def test_target_passed_pawn_without_abandoning_blockader(self):
        board = replay("master-00027:86")
        feature = "queen_targets_loose_passer_while_guarding_blockader"
        self.assertFeature(board, "e4d3", feature, {chess.C2: None, chess.D4: "N"})
        self.assertFeature(board, "e4d3", feature, {chess.C3: None, chess.B3: "p"})

    def test_only_king_escape_without_a_safe_followup_queen_check(self):
        from rules.defense.queen_checks import safe_queen_checks
        from rules.geometry import play

        feature = "king_escape_stops_safe_queen_checks"
        for ply, escape, control in (
            (92, "g4g3", {chess.E4: None, chess.D3: "Q"}),
            (95, "g7h6", {chess.G6: None, chess.G5: "p"}),
        ):
            board = replay(f"master-00027:{ply}")
            self.assertFeature(board, escape, feature, control)
            for move in board.generate_legal_moves(from_mask=board.kings):
                replies = tuple(safe_queen_checks(play(board, move)))
                if move.uci() == escape:
                    self.assertFalse(replies)
                else:
                    self.assertGreaterEqual(len(replies), 3)

    def test_leave_blockade_with_check_then_fork_or_return(self):
        board = replay("master-00027:94")
        feature = "queen_check_leaves_blockade_with_fork_or_return"
        analysis = self.assertFeature(board, "e4b7", feature, {chess.C5: None})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual({line_san(board, line) for line in witness.lines},
                         {"Qb7+ Kh8 Qc8+", "Qb7+ Kg8 Qc8+", "Qb7+ Kf8 Qc8+", "Qb7+ Kh6 Qe4"})
        self.assertFeature(board.mirror(), "e5b2", feature)
        board.push_san("Qb7+")
        board.push_san("Kh6")
        feature = "queen_restores_blockade_guard_with_pawn_pressure"
        analysis = self.assertFeature(board, "b7e4", feature, {chess.D1: None, chess.H5: "q"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Qe4 Qxc2 Qxc2")

    def test_new_guard_and_voluntary_return_are_distinct_history_signals(self):
        pressure = "queen_pressures_newly_reinforced_blockade_and_shelter"
        resume = "voluntary_king_return_invites_repeated_check"
        standing = "queen_and_passer_support_each_other_attacking_blockade_and_shelter"
        for ply, defended in ((93, chess.G2), (97, chess.C2), (101, chess.C2)):
            board = replay(f"master-00027:{ply}")
            analysis = self.assertFeature(board, "d1d2", standing, {chess.C3: None})
            signal, = [e for e in analysis.matches if e.rule == pressure]
            self.assertEqual(dict(signal.bindings)["reinforced"], defended)
            repeated = [e for e in analysis.matches if e.rule == resume]
            self.assertEqual(bool(repeated), ply != 93)
            if repeated:
                self.assertEqual(line_san(board, repeated[0].lines[0]), "Kg7 Qb7+ Kh6 Qe4")
            static = {e.rule for e in analyze(board.copy(stack=False)).matches}
            self.assertIn(standing, static)
            self.assertNotIn(pressure, static)
            self.assertNotIn(resume, static)
        # White is giving the check in this phase of the same cycle.
        self.assertFalse(any(e.rule == resume for e in analyze(replay("master-00027:98")).matches))

    def test_played_history_changes_the_choice_of_queen_or_king(self):
        model = load_readout(Path(__file__).resolve().parents[1] / "results" / "queue-readout.json")
        for ply in (93, 97, 101):
            board = replay(f"master-00027:{ply}")
            for history, expected in ((False, "Kg7"), (1, "Qd2"), (True, "Qd2")):
                with self.subTest(ply=ply, history=history):
                    position = board.copy(stack=history)
                    result = analyze(position)
                    moves = (move.uci() for move in result.moves)
                    choice = model.predict(moves, Features.from_analysis(result)).best_move
                    self.assertEqual(choice, board.parse_san(expected).uci())
