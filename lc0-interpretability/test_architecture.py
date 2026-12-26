"""Regression contracts for independent rules, evidence and corpus evaluation."""

from contextlib import closing, redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import chess

from corpus import collect, examples, open_store, prepare, repetition_controls
from network import encode
from position import case_board
from predictor import Features, Prediction, Readout, load_readout
from rules import analyze
from rules.core import Context, Explanation, Strength, When
from suite_cases import CASES, load_boards


class AnalysisTests(unittest.TestCase):
    def test_pawn_recapture_keeps_queen_guarding_pinned_bishop(self):
        board = chess.Board("r2qr1k1/3b1ppp/3p4/3P4/8/2b5/PP1QBPPP/R3K2R w KQ - 0 19")
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        analysis = analyze(board)
        prediction = model.predict((move.uci() for move in board.legal_moves), Features.from_analysis(analysis))
        self.assertEqual(prediction.best_move, "b2c3")
        self.assertTrue(board.is_pinned(chess.WHITE, chess.E2))
        with_pawn = board.copy(stack=False)
        with_pawn.push_san("bxc3")
        self.assertIn(chess.D2, with_pawn.attackers(chess.WHITE, chess.E2))
        board.push_san("Qxc3")
        self.assertNotIn(chess.C3, board.attackers(chess.WHITE, chess.E2))
        board.push_san("Bb5")
        self.assertEqual(set(board.attackers(chess.BLACK, chess.E2)), {chess.B5, chess.E8})

    def test_sicilian_knight_recaptures_with_queen_cover(self):
        board = chess.Board("r1bqkbnr/pp1ppppp/2n5/8/3pP3/5N2/PPP2PPP/RNBQKB1R w KQkq - 0 4")
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        analysis = analyze(board)
        prediction = model.predict((move.uci() for move in board.legal_moves), Features.from_analysis(analysis))
        self.assertEqual(prediction.best_move, "f3d4")
        line = tuple(map(chess.Move.from_uci, ("f3d4", "c6d4", "d1d4")))
        self.assertTrue(any(match.rule == "knight_takes_center_pawn_with_queen_recapture"
                            and line in match.lines for match in analysis.matches))
        for move in line:
            board.push_uci(move.uci())

    def test_bishop_retreat_preserves_recaptures_in_rook_ending(self):
        board = chess.Board("3r2k1/pb3p1p/6p1/2p5/2P1p3/1P1B1P2/P4KPP/3R4 w - - 0 25")
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        analysis = analyze(board)
        prediction = model.predict((move.uci() for move in board.legal_moves), Features.from_analysis(analysis))
        self.assertEqual(prediction.best_move, "d3e2")
        board.push_san("Be2")
        for capture, recapture in (("Rxd1", "Bxd1"), ("exf3", "Bxf3")):
            with self.subTest(capture=capture):
                position = board.copy(stack=False)
                position.push_san(capture)
                position.push_san(recapture)

    def test_pawn_capture_opens_backed_queen_exchange_and_mate_threat(self):
        board = chess.Board("3r1rk1/pb1q1p1p/1p2p1p1/2p5/2PP4/1P1Q4/P1B2PPP/3R1RK1 w - - 0 19")
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        analysis = analyze(board)
        prediction = model.predict((move.uci() for move in board.legal_moves), Features.from_analysis(analysis))
        self.assertEqual(prediction.best_move, "d4c5")
        board.push_san("dxc5")

        trade = board.copy(stack=False)
        trade.push_san("Qxd3")
        trade.push_san("Rxd3")
        self.assertFalse(trade.queens)

        analysis = analyze(board)
        prediction = model.predict((move.uci() for move in board.legal_moves), Features.from_analysis(analysis))
        self.assertEqual(prediction.best_move, "d7c6")
        board.push_san("Qc6")
        board.push(chess.Move.null())
        board.push_san("Qxg2#")
        self.assertTrue(board.is_checkmate())

    def test_queen_bishop_battery_and_pawn_defense(self):
        board = chess.Board("r2q1rk1/pbpn1ppp/1p2p3/4N3/2PP4/8/PPBQ1PPP/R4RK1 w - - 4 15")
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        attack = analyze(board)
        prediction = model.predict((move.uci() for move in board.legal_moves), Features.from_analysis(attack))
        self.assertEqual(prediction.best_move, "d2d3")
        self.assertIn("safe_queen_forms_bishop_mate_battery", {
            match.rule for match in attack.matches if match.move == chess.Move.from_uci("d2d3")
        })
        self.assertNotIn("safe_queen_forms_bishop_mate_battery", {
            match.rule for match in attack.matches if match.move == chess.Move.from_uci("d2h6")
        })
        board.push_san("Qd3")
        passed = board.copy(stack=False)
        passed.push(chess.Move.null())
        passed.push_san("Qxh7#")
        self.assertTrue(passed.is_checkmate())

        defense = analyze(board)
        prediction = model.predict((move.uci() for move in board.legal_moves), Features.from_analysis(defense))
        self.assertEqual(prediction.best_move, "g7g6")
        board.push_san("g6")
        self.assertFalse(any(board.san(move).endswith("#") for move in board.legal_moves))

    def test_queens_gambit_center_exchanges_and_pawn_cover(self):
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        cases = (
            ("rnbq1rk1/ppp1bppp/4pn2/3p4/2PP4/2NBPN2/PP3PPP/R1BQK2R b KQ - 4 6",
             "d5c4", "pawn_exchanges_to_open_queen_file", ("d5c4", "d3c4")),
            ("r1bq1rk1/pppnbppp/4pn2/3p4/2PP4/2NBPN2/PP3PPP/R1BQK2R w KQ - 5 7",
             "b2b3", "flank_pawn_opens_bishop_and_backs_exchange", ("b2b3", "d5c4", "b3c4")),
            ("r1bq1rk1/pppnbppp/4pn2/8/2PPp3/2NB1N2/PP3PPP/R1BQK2R w KQ - 0 8",
             "c3e4", "knight_takes_center_pawn_to_keep_bishop", ("c3e4", "f6e4", "d3e4")),
        )
        for fen, choice, rule, line in cases:
            with self.subTest(rule=rule):
                board = chess.Board(fen)
                analysis = analyze(board)
                prediction = model.predict((move.uci() for move in board.legal_moves),
                                           Features.from_analysis(analysis))
                self.assertEqual(prediction.best_move, choice)
                self.assertTrue(any(match.rule == rule and
                                    tuple(chess.Move.from_uci(move) for move in line) in match.lines
                                    for match in analysis.matches))
                for move in line:
                    board.push_uci(move)

    def test_queue_opening_prefers_a_supported_pawn_that_frees_the_bishop(self):
        board = chess.Board()
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        for root, target in ((board, "d2d4"), (board.mirror(), "d7d5")):
            with self.subTest(target=target):
                analysis = analyze(root)
                features = Features.from_analysis(analysis)
                prediction = model.predict((move.uci() for move in analysis.moves), features)
                self.assertEqual(prediction.best_move, target)
                self.assertIsNone(analysis.proof)
        for square, piece, expected in ((chess.D1, "R", "d2d4"),
                                        (chess.D1, "B", None),
                                        (chess.C1, None, None),
                                        (chess.F1, None, "d2d4")):
            with self.subTest(square=chess.square_name(square), piece=piece):
                edited = board.copy()
                edited.set_piece_at(square, chess.Piece.from_symbol(piece) if piece else None)
                moves = {match.move.uci() for match in analyze(edited).matches
                         if match.rule == "supported_center_pawn_advance"}
                self.assertEqual(moves, {expected} if expected else set())

    def test_queue_flank_pawn_contests_advance_when_knight_can_take_central_pawn(self):
        board = chess.Board()
        board.push_uci("d2d4")
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        analysis = analyze(board)
        prediction = model.predict((move.uci() for move in analysis.moves), Features.from_analysis(analysis))
        self.assertEqual(prediction.best_move, "d7d5")
        board.push_uci("g8f6")

        def matches(root):
            return [match for match in analyze(root).matches if match.rule == "flank_pawn_contests_center"]

        for root, target, line in ((board, "c2c4", ("e2e4", "f6e4")),
                                   (board.mirror(), "c7c5", ("e7e5", "f3e5"))):
            with self.subTest(target=target):
                matches_on_root = matches(root)
                self.assertEqual([match.move.uci() for match in matches_on_root], [target])
                self.assertEqual([move.uci() for move in matches_on_root[0].lines[0]], list(line))
                analysis = analyze(root)
                prediction = model.predict((move.uci() for move in analysis.moves), Features.from_analysis(analysis))
                self.assertEqual(prediction.best_move, target)

        for source, target in ((chess.D7, chess.D6), (chess.F6, chess.H6), (chess.D4, chess.D3)):
            with self.subTest(source=chess.square_name(source), target=chess.square_name(target)):
                edited = board.copy()
                edited.set_piece_at(target, edited.remove_piece_at(source))
                self.assertEqual(matches(edited), [])

    def test_queue_flank_pawn_challenges_the_center_without_hanging_to_another_pawn(self):
        board = chess.Board()
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        for move in ("d2d4", "g8f6", "g1f3"):
            board.push_uci(move)

        def matches(root):
            return {match.move.uci() for match in analyze(root).matches
                    if match.rule == "flank_pawn_challenges_occupied_center"}

        self.assertEqual(matches(board), set())
        for move, expected in (("d7d5", "c2c4"), ("e2e3", "c7c5"), ("c8f5", "c2c4")):
            board.push_uci(move)
            with self.subTest(ply=board.ply()):
                self.assertEqual(matches(board), {expected})
                analysis = analyze(board)
                prediction = model.predict((m.uci() for m in analysis.moves), Features.from_analysis(analysis))
                self.assertEqual(prediction.best_move, expected)

        for destination, expected in ((chess.B6, {"c2c4"}), (chess.B5, set()), (chess.B4, set())):
            with self.subTest(destination=chess.square_name(destination)):
                edited = board.copy()
                edited.set_piece_at(destination, edited.remove_piece_at(chess.B7))
                self.assertEqual(matches(edited), expected)

    def test_queue_center_support_and_knight_attack_on_bishop(self):
        board = chess.Board()
        for move in ("d2d4", "g8f6", "g1f3", "d7d5", "e2e3", "c8f5", "c2c4"):
            board.push_uci(move)
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        for played, expected in (("c7c6", "c7c6"), ("b1c3", "f3h4"),
                                 ("e7e6", "e7e6"), (None, "f3h4")):
            with self.subTest(ply=board.ply()):
                analysis = analyze(board)
                features = Features.from_analysis(analysis)
                prediction = model.predict((move.uci() for move in analysis.moves), features)
                self.assertEqual(prediction.best_move, expected)
                for match in analysis.matches:
                    for line in match.lines:
                        position = board.copy()
                        for move in line:
                            self.assertIn(move, position.legal_moves)
                            position.push(move)
                if board.ply() == 7:
                    supports = {match.move.uci() for match in analysis.matches
                                if match.rule == "pawn_reinforces_attacked_center"}
                    self.assertEqual(supports, {"c7c6", "e7e6"})
                    edited = board.copy()
                    edited.set_piece_at(chess.C3, edited.remove_piece_at(chess.C4))
                    self.assertFalse(any(match.rule == "pawn_reinforces_attacked_center"
                                         for match in analyze(edited).matches))
                if board.ply() == 8:
                    edited = board.copy()
                    edited.set_piece_at(chess.H6, edited.remove_piece_at(chess.H7))
                    self.assertFalse(any(match.rule == "knight_covers_bishop_retreat"
                                         for match in analyze(edited).matches))
            if played:
                board.push_uci(played)

    def test_queue_bishop_exchanges_development_and_castling(self):
        board = chess.Board()
        for move in "d2d4 g8f6 g1f3 d7d5 e2e3 c8f5 c2c4 c7c6 b1c3 e7e6 f1d3".split():
            board.push_uci(move)
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        for played, expected, rule, control in (
            ("f5d3", "f5g6", "bishop_retreat_preserves_pawn_recaptures", (chess.H7, chess.H6)),
            ("d1d3", "d1d3", "unrecapturable_piece_capture", (chess.B8, chess.B4)),
            ("b8d7", "f8b4", "bishop_develops_against_center_pressure", (chess.D5, chess.D6)),
            ("b2b3", "e1g1", "castles_behind_pawn_shelter", (chess.H2, None)),
            ("f8d6", "f8b4", "bishop_develops_against_center_pressure", (chess.C3, chess.B1)),
            ("e1g1", "e1g1", "castles_behind_pawn_shelter", (chess.H2, None)),
            (None, "e8g8", "castles_behind_pawn_shelter", (chess.H7, None)),
        ):
            with self.subTest(ply=board.ply()):
                analysis = analyze(board)
                features = Features.from_analysis(analysis)
                prediction = model.predict((move.uci() for move in analysis.moves), features)
                self.assertEqual(prediction.best_move, expected)
                self.assertIn(rule, features.moves[expected])
                for match in analysis.matches:
                    if match.rule != rule:
                        continue
                    for line in match.lines:
                        position = board.copy()
                        for move in line:
                            self.assertIn(move, position.legal_moves)
                            position.push(move)
                edited = board.copy()
                source, destination = control
                piece = edited.remove_piece_at(source)
                if destination is not None:
                    edited.set_piece_at(destination, piece)
                self.assertFalse(any(match.rule == rule and match.move.uci() == expected
                                     for match in analyze(edited).matches))
            if played:
                board.push_uci(played)

    def test_queue_fianchetto_rook_deployment_and_central_break(self):
        board = chess.Board()
        for move in ("d2d4 g8f6 g1f3 d7d5 e2e3 c8f5 c2c4 c7c6 b1c3 e7e6 f1d3 f5d3 "
                     "d1d3 b8d7 b2b3 f8d6 e1g1 e8g8").split():
            board.push_uci(move)
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        for played, expected, rule, control in (
            ("c1b2", "c1b2", "developing_bishop_diagonal_reaches_king_shelter", (chess.G8, chess.E8)),
            ("d8e7", "f8e8", "sheltered_king_rook_centralizes", (chess.F7, None)),
            ("a1d1", "e3e4", "supported_pawn_break_against_locked_center", (chess.D4, None)),
            ("a8d8", "f8d8", "rook_opposes_rook_on_central_file", (chess.D1, None)),
            (None, "e3e4", "supported_pawn_break_against_locked_center", (chess.D3, chess.E2)),
        ):
            with self.subTest(ply=board.ply()):
                analysis = analyze(board)
                features = Features.from_analysis(analysis)
                prediction = model.predict((move.uci() for move in analysis.moves), features)
                self.assertEqual(prediction.best_move, expected)
                self.assertIn(rule, features.moves[expected])
                if board.ply() == 18:
                    refutation = "king_takes_checking_queen_without_immediate_mate"
                    self.assertIn(refutation, features.moves["d3h7"])
                    self.assertLess(model.policy[refutation], 0.)
                edited = board.copy()
                source, destination = control
                piece = edited.remove_piece_at(source)
                if destination is not None:
                    edited.set_piece_at(destination, piece)
                self.assertFalse(any(match.rule == rule and match.move.uci() == expected
                                     for match in analyze(edited).matches))
            if played:
                board.push_uci(played)

    def test_queue_center_exchange_and_minor_piece_pressure(self):
        board = chess.Board()
        for move in ("d2d4 g8f6 g1f3 d7d5 e2e3 c8f5 c2c4 c7c6 b1c3 e7e6 f1d3 f5d3 "
                     "d1d3 b8d7 b2b3 f8d6 e1g1 e8g8 c1b2 d8e7 a1d1 a8d8 f1e1").split():
            board.push_uci(move)
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        for played, expected, rule, control in (
            ("d5c4", "d6b4", "bishop_pins_knight_pressuring_center_to_rook", (chess.E1, chess.F1)),
            ("b3c4", "b3c4", "pawn_capture_forms_central_pair", (chess.D4, None)),
            ("e6e5", "e6e5", "pawn_break_supported_by_bishop_and_queen", (chess.E7, chess.C7)),
            (None, "c3e4", "supported_knight_attacks_bishop_in_center", (chess.E5, None)),
        ):
            with self.subTest(ply=board.ply()):
                analysis = analyze(board)
                features = Features.from_analysis(analysis)
                prediction = model.predict((move.uci() for move in analysis.moves), features)
                self.assertEqual(prediction.best_move, expected)
                self.assertIn(rule, features.moves[expected])
                edited = board.copy()
                source, destination = control
                piece = edited.remove_piece_at(source)
                if destination is not None:
                    edited.set_piece_at(destination, piece)
                self.assertFalse(any(match.rule == rule and match.move.uci() == expected
                                     for match in analyze(edited).matches))
            if played:
                board.push_uci(played)

    def test_queue_minor_piece_recaptures_and_queen_retreats(self):
        board = chess.Board()
        for move in ("d2d4 g8f6 g1f3 d7d5 e2e3 c8f5 c2c4 c7c6 b1c3 e7e6 f1d3 f5d3 "
                     "d1d3 b8d7 b2b3 f8d6 e1g1 e8g8 c1b2 d8e7 a1d1 a8d8 f1e1 "
                     "d5c4 b3c4 e6e5 d4e5").split():
            board.push_uci(move)
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        for played, expected, rule, control in (
            ("d7e5", "d7e5", "knight_capture_unblocks_rook_support", {chess.D8: None, chess.C8: "r"}),
            ("f3e5", "d3e2", "queen_clears_rook_file_and_guards_attacked_knight", {chess.E5: None}),
            ("d6e5", "d6e5", "minor_piece_takes_minor_without_using_queen", {chess.E5: "P"}),
            ("d3e2", "d3c2", "queen_clears_rook_file_and_guards_attacked_knight", {chess.C3: None}),
            ("d8d1", "e7b4", "queen_adds_pressure_to_screened_bishop", {chess.B2: None}),
            ("e1d1", "e1d1", "rook_capture_keeps_knight_on_bishop_diagonal", {chess.B2: None}),
            (None, "f8d8", "rook_attacks_opposing_rook_on_central_file", {chess.F6: None, chess.D7: "n"}),
        ):
            with self.subTest(ply=board.ply()):
                analysis = analyze(board)
                features = Features.from_analysis(analysis)
                prediction = model.predict((move.uci() for move in analysis.moves), features)
                self.assertEqual(prediction.best_move, expected)
                self.assertIn(rule, features.moves[expected])
                edited = board.copy()
                for square, symbol in control.items():
                    edited.set_piece_at(square, chess.Piece.from_symbol(symbol) if symbol else None)
                self.assertFalse(any(match.rule == rule and match.move.uci() == expected
                                     for match in analyze(edited).matches))
            if played:
                board.push_uci(played)

    def test_queue_final_exchanges_and_king_activity(self):
        board = chess.Board()
        for move in ("d2d4 g8f6 g1f3 d7d5 e2e3 c8f5 c2c4 c7c6 b1c3 e7e6 f1d3 f5d3 "
                     "d1d3 b8d7 b2b3 f8d6 e1g1 e8g8 c1b2 d8e7 a1d1 a8d8 f1e1 "
                     "d5c4 b3c4 e6e5 d4e5 d7e5 f3e5 d6e5 d3e2 d8d1 e1d1 f8d8").split():
            board.push_uci(move)
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        king_rule = "king_approaches_center_in_minor_piece_endgame"
        for played, expected, rule, control in (
            ("d1d8", "h2h3", "edge_pawn_covers_knight_entry", {chess.F6: None, chess.F5: "n"}),
            ("e7d8", "e7d8", "unrecapturable_piece_capture", {}),
            ("e2d1", "h2h3", "edge_pawn_covers_knight_entry", {chess.G2: None}),
            ("d8d1", "d8a5", "queen_attacks_knight_and_its_edge_pawn", {chess.A2: None}),
            ("c3d1", "c3d1", "unrecapturable_piece_capture", {}),
            ("e5b2", "e5b2", "bishop_exchange_keeps_connected_flank_pawns", {chess.B7: None}),
            ("d1b2", "d1b2", "unrecapturable_piece_capture", {}),
            ("b7b5", "g8f8", king_rule, {chess.C1: "R"}),
            ("f2f3", "g1f1", king_rule, {chess.C8: "r"}),
            ("g8f8", "g8f8", king_rule, {}),
            ("g1f2", "g1f2", king_rule, {chess.F3: None, chess.F2: "P"}),
            ("f8e7", "f8e7", king_rule, {}),
        ):
            with self.subTest(ply=board.ply()):
                analysis = analyze(board)
                features = Features.from_analysis(analysis)
                prediction = model.predict((move.uci() for move in analysis.moves), features)
                self.assertEqual(prediction.best_move, expected)
                self.assertIn(rule, features.moves[expected])
                if board.ply() == 44:
                    self.assertGreater(features.moves[expected][rule], features.moves["g1f1"][rule])
                if control:
                    edited = board.copy()
                    for square, symbol in control.items():
                        edited.set_piece_at(square, chess.Piece.from_symbol(symbol) if symbol else None)
                    self.assertFalse(any(match.rule == rule and match.move.uci() == expected
                                         for match in analyze(edited).matches))
            board.push_uci(played)

    def test_partial_geometry_survives_broken_mate(self):
        board = case_board()
        move = board.parse_san("Rxf7+")
        board.set_piece_at(chess.H6, board.remove_piece_at(chess.H7))
        matches = [m for m in analyze(board).matches if m.move == move]
        self.assertIn("queen_guards_checking_capture", {m.rule for m in matches})
        self.assertNotIn("rook_bishop_double_check", {m.rule for m in matches})

    def test_conflicts_and_overlaps_remain_inspectable(self):
        board = chess.Board()
        a, b = map(board.parse_san, ["e4", "d4"])
        def both(context):
            yield Explanation(a, "first", (), strength=Strength.MATE)
            yield Explanation(a, "corroborating", (), strength=Strength.MATE)
            yield Explanation(b, "alternative", (), strength=Strength.MATE)
            yield Explanation(a, "partial", ())
        analysis = analyze(board, (both,))
        self.assertEqual(len(analysis.matches), 4)
        self.assertEqual(analysis.status, "ambiguous")
        self.assertIsNone(analysis.proof)
        self.assertEqual(analyze(board).status, "no_proof")

    def test_shared_prerequisites_and_child_history(self):
        board = case_board()
        context = Context(board)
        move = board.parse_san("Rxf7+")
        self.assertIs(context.child(move), context.child(move))
        self.assertEqual(context.child(move).move_stack, [*board.move_stack, move])
        calls = []
        def gate(context):
            calls.append(context)
            return False
        def unreachable(context):
            self.fail("A failed prerequisite should skip the family")
        analyze(board, (When(gate, (unreachable,)), When(gate, (unreachable,))))
        self.assertEqual(len(calls), 1)

    def test_numeric_features_pooled_once_per_candidate(self):
        board = chess.Board()
        move = board.parse_san("e4")
        def terms(context):
            yield Explanation(move, "test_move", (), activation=.5)
            yield Explanation(move, "test_move", ("Second witness",), activation=.5)
            yield Explanation(None, "test_position", (), activation=-.25)
        features = Features.from_analysis(analyze(board, (terms,)))
        self.assertEqual(features.moves, {"e2e4": {"test_move": .5}})
        self.assertEqual(features.position, {"test_move": 1., "test_position": -.25})
        model = Readout(policy={"test_move": 2.}, length={"test_position": 4.}, length_bias=10.)
        prediction = model.predict((m.uci() for m in board.legal_moves), features)
        self.assertAlmostEqual(sum(prediction.policy.values()), 1.)
        self.assertGreater(prediction.policy["e2e4"], prediction.policy["d2d4"])
        self.assertEqual(prediction.moves_left, 9.)
        model.update(Prediction(dict.fromkeys(prediction.policy, .05), [0., 1., 0.], 8.), features, .1)
        updated = model.predict(prediction.policy, features)
        self.assertLess(updated.policy["e2e4"], prediction.policy["e2e4"])
        self.assertGreater(updated.wdl[1], prediction.wdl[1])

    def test_probe_can_target_a_rival_at_the_same_ply(self):
        case = CASES[0]
        other = replace(case, slug="rival", target=case.rival, expect_target_policy=False, rule=None)
        boards, _ = load_boards((case, other))
        self.assertEqual(boards[other.slug].move_stack, boards[case.slug].move_stack)
        self.assertIn(boards[other.slug].parse_san(other.target), boards[other.slug].legal_moves)


class CompatibilityTests(unittest.TestCase):
    def test_move_only_entry_points(self):
        import reasoning

        model = Path(__file__).with_name("results") / "queue-readout.json"
        board = chess.Board()
        self.assertEqual(reasoning.choose_move(board, readout=load_readout(model)), chess.Move.from_uci("d2d4"))
        self.assertIsNone(reasoning.choose_move(board, readout=Readout()))
        output = io.StringIO()
        with patch("sys.argv", ["reasoning.py", "--best-move", "--fen", board.fen()]), redirect_stdout(output):
            self.assertEqual(reasoning.main(), 0)
        self.assertEqual(output.getvalue(), "d2d4\n")

    def test_decisions_match_all_archived_roots_and_controls(self):
        results = Path(__file__).with_name("results")
        boards, _ = load_boards()
        fixtures = [(case_board(), results / "case.json")]
        fixtures.extend((board, results / "suite" / slug / "case.json") for slug, board in boards.items())
        for board, path in fixtures:
            with self.subTest(case=path):
                data = json.loads(path.read_text())
                expected = data["symbolic"]["uci"] if "symbolic" in data else data["symbolic_move"]
                self.assertEqual(analyze(board).proof.move.uci(), expected)
                for edit in (data.get("edits") or data["counterfactuals"]).values():
                    edited = board.copy(stack=False)
                    for square, symbol in (edit.get("edits") or edit["pieces"]).items():
                        piece = chess.Piece.from_symbol(symbol) if symbol else None
                        edited.set_piece_at(chess.parse_square(square), piece)
                    match = analyze(edited).proof
                    reference = (edit.get("symbolic") or {}).get("uci") or edit.get("symbolic_move")
                    self.assertEqual(match.move.uci() if match else None, reference)

    def test_ep_fill_uses_the_original_custom_root(self):
        board = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq e6 0 1")
        planes = encode(board, repeat_fen=True)
        for age in range(1, 8):
            self.assertEqual(planes[chess.E7, 13 * age + 6], 1)
            self.assertEqual(planes[chess.E5, 13 * age + 6], 0)
        board.push_san("Nf3")
        # Black-oriented encoding flips ranks and makes the pawn friendly.
        self.assertEqual(encode(board, repeat_fen=True)[chess.E2, 13 * 7], 1)


class CorpusTests(unittest.TestCase):
    def test_repetition_controls_clear_history_and_skip_existing_inputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "identity"
            weights.write_bytes(b"synthetic teacher")
            pgn = root / "cycle.pgn"
            pgn.write_text('[DatasetId "a"]\n\n1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 *\n')
            with closing(open_store(root / "test.db", weights)) as db, patch("network.Network") as net:
                forward = net.return_value.forward
                forward.return_value.legal_logits.side_effect = lambda board: {m: 0. for m in board.legal_moves}
                forward.return_value.wdl.tolist.return_value = [.2, .5, .3]
                forward.return_value.moves_left = 10.
                with redirect_stdout(io.StringIO()):
                    collect(db, pgn, weights, stride=1, fixtures=False, limit=None,
                            locators={"a": {4}}, for_fit=True)
                prepare(db, "v1")
                queue = list(examples(db, "train", "v1"))
                self.assertIn("resumes_recent_cycle", queue[0][1].position)
                self.assertEqual(forward.call_args.args[0][0, 12], 1)
                controls, info = repetition_controls(db, queue * 2, weights)
                self.assertEqual(info["positions"], 1)
                self.assertNotIn("resumes_recent_cycle", controls[0][1].position)
                self.assertEqual(forward.call_count, 2)
                self.assertEqual(forward.call_args.args[0][0, 12], 0)
                self.assertEqual(forward.call_args.args[0][0, 109], 4)

                # The same position and clock already occur without
                # history as another game's starting board.
                fen = chess.STARTING_FEN.replace("0 1", "4 3")
                pgn.write_text(f'[DatasetId "b"]\n[SetUp "1"]\n[FEN "{fen}"]\n\n3. Nf3 *\n')
                with redirect_stdout(io.StringIO()):
                    collect(db, pgn, weights, stride=1, fixtures=False, limit=None)
                db.execute("UPDATE games SET split='validation' WHERE name='b'")
                self.assertEqual(repetition_controls(db, queue, weights)[0], [])
                self.assertEqual(forward.call_count, 3)

    def test_explicit_fen_control_for_a_nonrepeated_position(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "identity"
            weights.write_bytes(b"synthetic teacher")
            pgn = root / "early.pgn"
            pgn.write_text('[DatasetId "a"]\n\n1. e4 e5 2. Nf3 *\n')
            with closing(open_store(root / "test.db", weights)) as db, patch("network.Network") as net:
                forward = net.return_value.forward
                forward.return_value.legal_logits.side_effect = lambda board: {m: 0. for m in board.legal_moves}
                forward.return_value.wdl.tolist.return_value = [.2, .5, .3]
                forward.return_value.moves_left = 10.
                with redirect_stdout(io.StringIO()):
                    collect(db, pgn, weights, stride=1, fixtures=False, limit=None,
                            locators={"a": {1, 2}}, for_fit=True)
                prepare(db, "v1")
                queue = list(examples(db, "train", "v1"))
                self.assertEqual(repetition_controls(db, queue, weights)[0], [])
                location = queue[1][-1]
                controls, info = repetition_controls(db, queue, weights, cycles=False, extra={location})
                self.assertEqual(info["positions"], 1)
                self.assertEqual(controls[0][-1], location)
                self.assertEqual(forward.call_count, 3)
                original = forward.call_args_list[1].args[0]
                cleared = forward.call_args_list[2].args[0]
                self.assertTrue((original[:, :13] == cleared[:, :13]).all())
                # The en passant square alone reconstructs the last double
                # push. The preceding position before e4 still differs.
                self.assertTrue((original[:, 13:26] == cleared[:, 13:26]).all())
                self.assertEqual(original[chess.E2, 26], 1)
                self.assertEqual(cleared[chess.E4, 26], 1)

                # Each intervention starts from the same stackless root.
                # Both the legal policy and the features follow the edited board.
                edits = {location[1:]: ["g1f3", "b1c3", "g1f3"]}
                edited, info = repetition_controls(db, queue, weights, cycles=False, edits=edits)
                self.assertEqual(info["positions"], 2)
                self.assertEqual(forward.call_count, 5)
                cases = [(chess.F3, chess.C3, "f3g5"), (chess.C3, chess.F3, "c3b5")]
                for sample, call, (moved, other, jump) in zip(edited, forward.call_args_list[3:], cases, strict=True):
                    target, features, _, _, origin = sample
                    self.assertEqual(origin, location)
                    self.assertIn(jump, target.policy)
                    self.assertIn(jump, features.moves)
                    planes = call.args[0]
                    self.assertEqual(planes[moved, 1], 1)
                    self.assertEqual(planes[moved, 27], 1)
                    self.assertEqual(planes[other, 1], 0)

    def test_resume_and_shared_input_split(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "identity"
            weights.write_bytes(b"synthetic teacher")
            pgn = root / "two.pgn"
            pgn.write_text('[DatasetId "a"]\n\n1. e4 e5 *\n\n[DatasetId "b"]\n\n1. d4 d5 *\n')
            with closing(open_store(root / "test.db", weights)) as db, patch("network.Network") as net:
                target = net.return_value.forward.return_value
                target.legal_logits.side_effect = lambda board: {m: 0. for m in board.legal_moves}
                target.wdl.tolist.return_value = [.2, .5, .3]
                target.moves_left = 10.
                for _ in range(2):
                    with redirect_stdout(io.StringIO()):
                        collect(db, pgn, weights, stride=1, fixtures=False, limit=None)
                self.assertEqual(net.return_value.forward.call_count, 3)
                with db:
                    db.execute("UPDATE games SET split=CASE name WHEN 'a' THEN 'train' ELSE 'test' END")
                for _ in range(2):
                    prepare(db, "rules_v1")
                self.assertEqual(len(list(examples(db, "train", "rules_v1"))), 2)
                self.assertEqual(len(list(examples(db, "test", "rules_v1"))), 1)
                self.assertEqual(db.execute("SELECT COUNT(*) FROM evidence").fetchone()[0], 4)
