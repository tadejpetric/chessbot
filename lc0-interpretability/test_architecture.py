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

from corpus import collect, examples, open_store, prepare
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

    def test_second_queue_game_pawn_and_knight_tempo(self):
        board = chess.Board()
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        for played, expected, rule, control in (
            ("e2e4", "d2d4", "supported_center_pawn_advance", {}),
            ("g8f6", "e7e5", "pawn_meets_opposing_center_pawn", {chess.E4: None, chess.E3: "P"}),
            ("e4e5", "e4e5", "attacked_center_pawn_advances_against_knight", {chess.F6: None, chess.H6: "n"}),
            ("f6d5", "f6d5", "knight_evades_pawn_to_own_center", {chess.C2: None, chess.C4: "P"}),
            ("d2d4", "c2c4", "flank_pawn_chases_knight_beside_advanced_pawn", {chess.D5: None, chess.B6: "n"}),
            ("d7d6", "d7d6", "supported_pawn_challenges_piece_in_own_center", {chess.E5: None, chess.F5: "P"}),
            ("g1f3", "c2c4", "flank_pawn_challenges_occupied_center", {}),
            ("c8g4", "d6e5", "pawn_captures_piece_in_own_center", {chess.E5: None}),
            (None, "c2c4", "flank_pawn_challenges_occupied_center", {}),
        ):
            with self.subTest(ply=board.ply()):
                analysis = analyze(board)
                features = Features.from_analysis(analysis)
                prediction = model.predict((move.uci() for move in analysis.moves), features)
                self.assertEqual(prediction.best_move, expected)
                self.assertIn(rule, features.moves[expected])
                if control:
                    edited = board.copy()
                    edited.ep_square = None
                    for square, symbol in control.items():
                        edited.set_piece_at(square, chess.Piece.from_symbol(symbol) if symbol else None)
                    self.assertFalse(any(match.rule == rule and match.move.uci() == expected
                                         for match in analyze(edited).matches))
            if played:
                board.push_uci(played)

    def test_second_queue_game_bishop_activity_and_development(self):
        board = chess.Board()
        for move in "e2e4 g8f6 e4e5 f6d5 d2d4 d7d6 g1f3 c8g4 f1c4".split():
            board.push_uci(move)
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        for played, expected, rule, control in (
            ("e7e6", "e7e6", "pawn_defends_knight_and_opens_bishop_diagonal", {chess.F8: None}),
            ("e1g1", "h2h3", "pawn_chases_bishop_pinning_knight", {chess.G4: None, chess.H5: "b"}),
            ("d5b6", "d6e5", "pawn_captures_piece_in_own_center", {}),
            ("c4e2", "c4e2", "bishop_retreat_guards_knight_against_bishop", {chess.B6: None, chess.D7: "n"}),
            ("f8e7", "b8c6", "knight_develops_against_pawn_under_bishop_pressure", {chess.F3: None}),
            ("h2h3", "e5d6", "pawn_capture_invites_adjacent_bishop_recapture", {chess.E7: None, chess.F8: "b"}),
            ("g4h5", "g4f5", "bishop_retreat_attacks_pawn_that_chased_it", {chess.H3: None, chess.H2: "P"}),
            ("c1f4", "e5d6", "pawn_capture_invites_adjacent_bishop_recapture", {chess.E7: None}),
            ("b8c6", "b8c6", "knight_develops_against_pawn_under_bishop_pressure", {chess.H5: None}),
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
                if control:
                    edited = board.copy()
                    edited.ep_square = None
                    for square, symbol in control.items():
                        edited.set_piece_at(square, chess.Piece.from_symbol(symbol) if symbol else None)
                    self.assertFalse(any(match.rule == rule and match.move.uci() == expected
                                         for match in analyze(edited).matches))
            board.push_uci(played)

    def test_second_queue_game_queenside_expansion(self):
        board = chess.Board()
        for move in ("e2e4 g8f6 e4e5 f6d5 d2d4 d7d6 g1f3 c8g4 f1c4 e7e6 "
                     "e1g1 d5b6 c4e2 f8e7 h2h3 g4h5 c1f4 b8c6").split():
            board.push_uci(move)
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        for played, expected, rule, control in (
            ("c2c3", "c2c3", "pawn_defends_center_against_knight_capture", {chess.C6: None, chess.A5: "n"}),
            ("e8g8", "d6e5", "knight_backs_capture_in_own_center", {chess.C6: None, chess.A5: "n"}),
            ("b1d2", "b1d2", "developing_knight_guards_attacked_knight", {chess.C3: None, chess.C2: "P"}),
            ("d6d5", "d6e5", "pawn_captures_piece_in_own_center", {}),
            ("b2b4", "a2a4", "edge_pawn_advances_with_queen_recapture", {chess.B6: None, chess.D7: "n"}),
            ("a7a5", "a7a5", "rook_backed_edge_pawn_challenges_flank_pawn", {chess.A8: None, chess.B8: "r"}),
            ("a2a3", "b4b5", "flank_pawn_escapes_pawn_and_attacks_minor", {chess.A5: None}),
            ("d8d7", "a5b4", "knight_backed_edge_capture_opens_rook_file", {chess.A8: None, chess.B8: "r"}),
            ("d1c2", "b4b5", "flank_pawn_escapes_pawn_and_attacks_minor", {chess.C6: None, chess.B8: "n"}),
            ("h5g6", "h5g6", "bishop_attacks_queen_with_inner_pawn_support", {chess.C2: None, chess.B3: "Q"}),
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
                if control:
                    edited = board.copy()
                    edited.ep_square = None
                    for square, symbol in control.items():
                        edited.set_piece_at(square, chess.Piece.from_symbol(symbol) if symbol else None)
                    self.assertFalse(any(match.rule == rule and match.move.uci() == expected
                                         for match in analyze(edited).matches))
            board.push_uci(played)

    def test_second_queue_game_bishop_exchanges_around_king_shelter(self):
        board = chess.Board("r4rk1/1ppqbppp/1nn1p1b1/p2pP3/1P1P1B2/P1P2N1P/2QNBPP1/R4RK1 w - - 3 15")
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        queen_retreat = "queen_evades_bishop_behind_contested_pawn"
        shelter_preservation = "bishop_exchanges_to_preserve_king_shelter"
        queen_support = "queen_backs_bishop_exchange_into_king_shelter"
        for played, expected, rule, control in (
            ("e2d3", "c2b3", queen_retreat, {chess.B6: None, chess.C8: "n"}),
            ("f8c8", "g6d3", shelter_preservation, {chess.G8: None, chess.H8: "k"}),
            ("f1b1", "d3g6", queen_support, {chess.C2: None, chess.B3: "Q"}),
            ("e7f8", "g6d3", shelter_preservation, {}),
            ("h3h4", "d3g6", queen_support, {}),
            ("c6e7", "g6d3", shelter_preservation, {}),
        ):
            with self.subTest(ply=board.ply()):
                analysis = analyze(board)
                features = Features.from_analysis(analysis)
                self.assertEqual(model.predict((move.uci() for move in analysis.moves), features).best_move, expected)
                self.assertIn(rule, features.moves[expected])
                for match in analysis.matches:
                    if match.rule != rule:
                        continue
                    for line in match.lines:
                        position = board.copy(stack=False)
                        for move in line:
                            self.assertIn(move, position.legal_moves)
                            position.push(move)
                if control:
                    edited = board.copy(stack=False)
                    for square, symbol in control.items():
                        edited.set_piece_at(square, chess.Piece.from_symbol(symbol) if symbol else None)
                    self.assertTrue(edited.is_valid())
                    self.assertFalse(any(match.rule == rule and match.move.uci() == expected
                                         for match in analyze(edited).matches))
            board.push_uci(played)

    def test_second_queue_game_flank_pawns_and_queen_exchange(self):
        board = chess.Board("r1r2bk1/1ppqnppp/1n2p1b1/p2pP3/1P1P1B1P/P1PB1N2/2QN1PP1/RR4K1 w - - 1 18")
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        for played, expected, rule, control in (
            ("g2g3", "h4h5", "edge_pawn_thrust_with_bishop_countercheck", {chess.C2: None, chess.B3: "Q"}),
            ("d7a4", "h7h6", "edge_pawn_leaves_bishop_countercheck_target", {chess.E7: None, chess.C6: "n"}),
            ("f3e1", "d2b3", "rook_backed_knight_screens_queen_exchange", {chess.B6: None, chess.B8: "n"}),
            ("a4c2", "a4c2", "queen_trades_with_bishop_recapture", {chess.C2: "R"}),
            ("d3c2", "d3c2", "bishop_takes_queen_without_leaving_bishop_hanging", {chess.G6: None, chess.B3: "b"}),
            ("g6c2", "g6c2", "bishop_exchanges_to_preserve_king_shelter", {}),
            ("e1c2", "e1c2", "unrecapturable_piece_capture", {}),
        ):
            with self.subTest(ply=board.ply()):
                analysis = analyze(board)
                features = Features.from_analysis(analysis)
                self.assertEqual(model.predict((move.uci() for move in analysis.moves), features).best_move, expected)
                self.assertIn(rule, features.moves[expected])
                for match in analysis.matches:
                    if match.rule != rule or match.move.uci() != expected:
                        continue
                    for line in match.lines:
                        position = board.copy(stack=False)
                        for move in line:
                            self.assertIn(move, position.legal_moves)
                            position.push(move)
                if control:
                    edited = board.copy(stack=False)
                    for square, symbol in control.items():
                        edited.set_piece_at(square, chess.Piece.from_symbol(symbol) if symbol else None)
                    self.assertTrue(edited.is_valid())
                    self.assertFalse(any(match.rule == rule and match.move.uci() == expected
                                         for match in analyze(edited).matches))
            board.push_uci(played)

    def test_second_queue_game_queenside_pressure_after_queen_trade(self):
        board = chess.Board("r1r2bk1/1pp1nppp/1n2p3/p2pP3/1P1P1B1P/P1P3P1/2NN1P2/RR4K1 b - - 0 21")
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        pawn_escape = "pawn_leaves_knight_attack_under_knight_cover"
        for played, expected, rule, control in (
            ("b6a4", "b6a4", "flank_knight_threatens_undefended_pawn", {chess.C3: None}),
            ("b1b3", "b1b3", "rook_lifts_to_guard_pawn_attacked_by_knight", {chess.A4: None, chess.B6: "n"}),
            ("b7b6", "b7b6", "pawn_prepares_rook_backed_break", {chess.C7: None}),
            ("g1f1", "c3c4", pawn_escape, {chess.D2: None, chess.F3: "N"}),
            ("c7c5", "c7c5", "pawn_break_with_rook_and_pawn_support", {chess.B6: None, chess.B7: "p"}),
            ("b4c5", "d4c5", "central_pawn_captures_to_open_knight_square", {chess.A4: None, chess.B8: "n"}),
            ("b6c5", "b6c5", "pawn_capture_forms_central_pair", {}),
            ("d4c5", "c3c4", pawn_escape, {chess.A4: None, chess.B6: "n"}),
            ("c8c5", "a4c5", "knight_takes_pawn_with_tempo_against_rook", {chess.B3: None, chess.B1: "R"}),
        ):
            with self.subTest(ply=board.ply()):
                analysis = analyze(board)
                features = Features.from_analysis(analysis)
                self.assertEqual(model.predict((move.uci() for move in analysis.moves), features).best_move, expected)
                self.assertIn(rule, features.moves[expected])
                for match in analysis.matches:
                    if match.rule != rule or match.move.uci() != expected:
                        continue
                    for line in match.lines:
                        position = board.copy(stack=False)
                        for move in line:
                            self.assertIn(move, position.legal_moves)
                            position.push(move)
                if control:
                    edited = board.copy(stack=False)
                    edited.ep_square = None
                    for square, symbol in control.items():
                        edited.set_piece_at(square, chess.Piece.from_symbol(symbol) if symbol else None)
                    self.assertTrue(edited.is_valid())
                    self.assertFalse(any(match.rule == rule and match.move.uci() == expected
                                         for match in analyze(edited).matches))
            board.push_uci(played)

    def test_second_queue_game_rooks_and_knights_on_contested_file(self):
        board = chess.Board("r4bk1/4nppp/4p3/p1rpP3/n4B1P/PRP3P1/2NN1P2/R4K2 w - - 0 26")
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        knight_outpost = "knight_blocks_pawn_and_covers_rook"
        rook_retreat = "rook_retreats_from_bishop_along_contested_file"
        for played, expected, rule, control in (
            ("d2b1", "c2d4", knight_outpost, {chess.B3: None, chess.B1: "R"}),
            ("a8c8", "c5c8", rook_retreat, {chess.F4: None}),
            ("f4e3", "c2d4", knight_outpost, {}),
            ("c5c4", "c5c7", rook_retreat, {chess.C8: None, chess.A8: "r"}),
            ("e3d4", "c2d4", knight_outpost, {chess.D5: None}),
            ("e7c6", "e7f5", "knight_joins_rook_attack_on_bishop", {chess.C4: None, chess.C5: "r"}),
            ("b3b5", "a1a2", "rook_covers_knight_before_bishop_exchange_opens_file",
             {chess.C2: None, chess.E3: "N"}),
            ("c6d4", "c6d4", "knight_exchange_exploits_pawn_screen", {chess.C3: None}),
            ("c2d4", "c2d4", "knight_recaptures_without_opening_rook_line",
             {chess.C4: None, chess.B4: "r", chess.C8: None, chess.A8: "r"}),
            ("a4c3", "a4c3", "knight_removes_pawn_defending_rook_target", {chess.D4: None, chess.E2: "N"}),
            ("b1c3", "b1c3", "knight_captures_knight_forking_rook", {chess.B5: None, chess.B3: "R"}),
            ("c4d4", "c4d4", "rook_capture_unmasks_attack_on_knight", {chess.C8: None, chess.A8: "r"}),
        ):
            with self.subTest(ply=board.ply()):
                analysis = analyze(board)
                features = Features.from_analysis(analysis)
                self.assertEqual(model.predict((move.uci() for move in analysis.moves), features).best_move, expected)
                self.assertIn(rule, features.moves[expected])
                for match in analysis.matches:
                    if match.rule != rule or match.move.uci() != expected:
                        continue
                    for line in match.lines:
                        position = board.copy(stack=False)
                        for move in line:
                            self.assertIn(move, position.legal_moves)
                            position.push(move)
                if control:
                    edited = board.copy(stack=False)
                    for square, symbol in control.items():
                        edited.set_piece_at(square, chess.Piece.from_symbol(symbol) if symbol else None)
                    self.assertTrue(edited.is_valid())
                    self.assertFalse(any(match.rule == rule and match.move.uci() == expected
                                         for match in analyze(edited).matches))
            board.push_uci(played)

    def test_second_queue_game_final_rook_and_king_shelter_tactics(self):
        board = chess.Board("2r2bk1/5ppp/4p3/pR1pP3/3r3P/P1N3P1/5P2/R4K2 w - - 0 32")
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        for played, expected, rule, control in (
            ("c3e2", "c3e2", "knight_evades_rook_and_attacks_other_rook", {chess.C8: None, chess.A8: "r"}),
            ("d4a4", "d4a4", "rook_guards_pawn_and_attacks_its_opponent", {chess.A3: None}),
            ("f1e1", "h4h5", "edge_pawn_restricts_shelter_pawn", {chess.G7: None, chess.G6: "p"}),
            ("a4a3", "f8a3", "bishop_takes_pawn_under_rook_cover", {chess.C8: None, chess.D8: "r"}),
            ("a1b1", "a1a3", "rook_trades_with_invader_on_edge_file", {chess.F8: None}),
            ("f8b4", "f8b4", "pawn_backed_bishop_check_with_mate_branch", {chess.A5: None}),
            ("e1f1", "e1f1", "king_evasion_avoids_mate_and_exchange_loss", {chess.A5: None}),
            ("a3d3", "h7h5", "shelter_edge_pawn_locks_opposing_pawn", {chess.E2: None, chess.F4: "N"}),
        ):
            with self.subTest(ply=board.ply()):
                analysis = analyze(board)
                features = Features.from_analysis(analysis)
                self.assertEqual(model.predict((move.uci() for move in analysis.moves), features).best_move, expected)
                self.assertIn(rule, features.moves[expected])
                for match in analysis.matches:
                    if match.rule != rule or match.move.uci() != expected:
                        continue
                    for line in match.lines:
                        position = board.copy(stack=False)
                        for move in line:
                            self.assertIn(move, position.legal_moves)
                            position.push(move)
                edited = board.copy(stack=False)
                for square, symbol in control.items():
                    edited.set_piece_at(square, chess.Piece.from_symbol(symbol) if symbol else None)
                self.assertTrue(edited.is_valid())
                self.assertFalse(any(match.rule == rule and match.move.uci() == expected
                                     for match in analyze(edited).matches))
            board.push_uci(played)

    def test_third_queue_game_pins_and_kingside_pressure(self):
        board = chess.Board()
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        for played, expected, rule, control in (
            ("e2e4", "d2d4", "supported_center_pawn_advance", {}),
            ("e7e6", "e7e5", "pawn_meets_opposing_center_pawn", {}),
            ("d2d4", "d2d4", "supported_center_pawn_advance", {}),
            ("d7d5", "d7d5", "pawn_meets_opposing_center_pawn", {}),
            ("b1c3", "b1c3", "knight_develops_to_contest_center_pawns", {chess.D5: None, chess.D6: "p"}),
            ("f8b4", "f8b4", "bishop_pins_knight_defending_attacked_pawn", {chess.C3: None}),
            ("e4e5", "e4e5", "pawn_advances_when_knight_defender_is_pinned", {chess.B4: None, chess.E7: "b"}),
            ("g8e7", "g8e7", "knight_clears_castling_while_avoiding_advanced_pawn", {chess.E5: None, chess.E4: "P"}),
            ("a2a3", "a2a3", "edge_pawn_challenges_bishop_pin_to_king", {chess.B2: None}),
            ("b4c3", "b4c3", "attacked_bishop_takes_pinned_knight_with_check", {chess.A3: None, chess.A2: "P"}),
            ("b2c3", "b2c3", "unrecapturable_piece_capture", {}),
            ("b7b6", "c7c5", "flank_pawn_break_on_doubled_pawn_file", {chess.C2: None}),
            ("d1g4", "d1g4", "queen_develops_against_pawn_and_corner_rook", {chess.G7: None}),
            ("e7f5", "e7g6", "knight_screens_queen_attack_under_pawn_cover", {chess.H7: None, chess.H6: "p"}),
            ("f1d3", "f1b5", "bishop_checks_to_induce_flank_pawn_block", {chess.B6: None, chess.B7: "p"}),
            ("h7h5", "h7h5", "rook_backed_edge_pawn_chases_queen_attacking_knight", {chess.F5: None, chess.E7: "n"}),
        ):
            with self.subTest(ply=board.ply()):
                analysis = analyze(board)
                features = Features.from_analysis(analysis)
                self.assertEqual(model.predict((move.uci() for move in analysis.moves), features).best_move, expected)
                self.assertIn(rule, features.moves[expected])
                for match in analysis.matches:
                    if match.rule != rule or match.move.uci() != expected:
                        continue
                    for line in match.lines:
                        position = board.copy(stack=False)
                        for move in line:
                            self.assertIn(move, position.legal_moves)
                            position.push(move)
                if control:
                    edited = board.copy(stack=False)
                    edited.ep_square = None
                    for square, symbol in control.items():
                        edited.set_piece_at(square, chess.Piece.from_symbol(symbol) if symbol else None)
                    self.assertTrue(edited.is_valid())
                    self.assertFalse(any(match.rule == rule and match.move.uci() == expected
                                         for match in analyze(edited).matches))
            board.push_uci(played)

    def test_third_queue_game_queen_threats_and_center_exchanges(self):
        board = chess.Board("rnbqk2r/p1p2pp1/1p2p3/3pPn1p/3P2Q1/P1PB4/2P2PPP/R1B1K1NR w KQkq - 0 9")
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        bishop_tempo = "queen_backs_bishop_development_against_queen"
        central_exchange = "flank_pawn_captures_to_open_doubled_pawn_file"
        for played, expected, rule, control in (
            ("g4h3", "g4f3", "queen_evades_pawn_and_keeps_knight_under_attack", {chess.H5: None, chess.H7: "p"}),
            ("c7c5", "c8a6", "bishop_develops_on_flank_to_offer_exchange", {chess.B6: None, chess.B7: "p"}),
            ("d3f5", "g1e2", "knight_develops_without_screening_queen_bishop", {chess.H3: None, chess.G3: "Q"}),
            ("e6f5", "e6f5", "pawn_capture_opens_bishop_cover", {chess.C8: None}),
            ("h3g3", "h3g3", "queen_switches_to_attack_shelter_and_guard_advanced_pawn", {chess.E5: None}),
            ("e8f8", "e8f8", "king_steps_off_queen_file_to_guard_pawn", {chess.G3: None, chess.F3: "Q"}),
            ("h2h4", "c1g5", bishop_tempo, {chess.D8: None, chess.E8: "q"}),
            ("b8c6", "c5d4", central_exchange, {chess.C3: None}),
            ("c1g5", "c1g5", bishop_tempo, {chess.G3: None, chess.H3: "Q"}),
            ("f7f6", "d8e8", "queen_evades_bishop_and_pins_pawn_to_king", {chess.G5: None, chess.C1: "B"}),
            ("e5f6", "g5f4", "bishop_retreat_covers_advanced_center_pawn", {chess.E5: None}),
            ("g7f6", "g7f6", "shelter_pawn_captures_intruding_pawn_under_queen_cover", {chess.G5: None, chess.C1: "B"}),
            ("g5e3", "g5e3", "bishop_retreat_covers_home_center_pawn", {chess.D4: None}),
            ("d8e7", "c5d4", central_exchange, {chess.C3: None}),
        ):
            with self.subTest(ply=board.ply()):
                analysis = analyze(board)
                features = Features.from_analysis(analysis)
                self.assertEqual(model.predict((move.uci() for move in analysis.moves), features).best_move, expected)
                self.assertIn(rule, features.moves[expected])
                for match in analysis.matches:
                    if match.rule != rule or match.move.uci() != expected:
                        continue
                    for line in match.lines:
                        position = board.copy(stack=False)
                        for move in line:
                            self.assertIn(move, position.legal_moves)
                            position.push(move)
                edited = board.copy(stack=False)
                edited.ep_square = None
                for square, symbol in control.items():
                    edited.set_piece_at(square, chess.Piece.from_symbol(symbol) if symbol else None)
                self.assertTrue(edited.is_valid())
                self.assertFalse(any(match.rule == rule and match.move.uci() == expected
                                     for match in analyze(edited).matches))
            board.push_uci(played)

    def test_third_queue_game_rook_files_and_knight_targets(self):
        board = chess.Board("r1b2k1r/p3q3/1pn2p2/2pp1p1p/3P3P/P1P1B1Q1/2P2PP1/R3K1NR w KQ - 2 16")
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        knight_attack = "queen_backs_knight_attacking_multiple_targets"
        central_exchange = "flank_pawn_captures_to_open_doubled_pawn_file"
        rook_alignment = "king_side_rook_lines_up_behind_bishop"
        knight_defense = "knight_retreats_to_guard_two_pawns"
        for played, expected, rule, control in (
            ("g1e2", "g1e2", "knight_develops_without_screening_queen_bishop", {chess.E3: None, chess.C1: "B"}),
            ("c8e6", "c5d4", central_exchange, {}),
            ("e1g1", "e2f4", knight_attack, {chess.G3: None, chess.H3: "Q"}),
            ("f8f7", "f8f7", "king_steps_behind_pawn_to_open_rook_lane", {chess.F6: None}),
            ("e2f4", "e2f4", knight_attack, {chess.G3: None, chess.H3: "Q"}),
            ("a8g8", "a8g8", "rook_attacks_queen_and_keeps_adjacent_rook", {chess.G3: None, chess.F3: "Q"}),
            ("g3f3", "g3f3", "queen_leaves_rook_file_and_joins_knight_pressure", {chess.H5: None}),
            ("e7d7", "c5d4", central_exchange, {}),
            ("a1d1", "f1e1", rook_alignment, {chess.E3: None, chess.C1: "B"}),
            ("c5c4", "c5d4", central_exchange, {}),
            ("f1e1", "f1e1", rook_alignment, {chess.E6: None, chess.C8: "b"}),
            ("g8g4", "c6e7", knight_defense, {chess.D5: None}),
            ("g2g3", "e3c1", "bishop_steps_clear_of_two_rook_files", {chess.D1: None, chess.A1: "R"}),
            ("f7f8", "c6e7", knight_defense, {chess.F5: None}),
        ):
            with self.subTest(ply=board.ply()):
                analysis = analyze(board)
                features = Features.from_analysis(analysis)
                self.assertEqual(model.predict((move.uci() for move in analysis.moves), features).best_move, expected)
                self.assertIn(rule, features.moves[expected])
                for match in analysis.matches:
                    if match.rule != rule or match.move.uci() != expected:
                        continue
                    for line in match.lines:
                        position = board.copy(stack=False)
                        for move in line:
                            self.assertIn(move, position.legal_moves)
                            position.push(move)
                if control:
                    edited = board.copy(stack=False)
                    edited.ep_square = None
                    for square, symbol in control.items():
                        edited.set_piece_at(square, chess.Piece.from_symbol(symbol) if symbol else None)
                    self.assertTrue(edited.is_valid())
                    self.assertFalse(any(match.rule == rule and match.move.uci() == expected
                                         for match in analyze(edited).matches))
            board.push_uci(played)

    def test_third_queue_game_final_discovery_and_king_checks(self):
        board = chess.Board("5k1r/p2q4/1pn1bp2/3p1p1p/2pP1NrP/P1P1BQP1/2P2P2/3RR1K1 w - - 1 23")
        model = load_readout(Path(__file__).with_name("results") / "queue-readout.json")
        for played, expected, rule, control in (
            ("f4e6", "f4e6", "knight_check_invites_queen_onto_discovery_file", {chess.E1: None, chess.F1: "R"}),
            ("d7e6", None, None, {}),
            ("e3h6", "e3h6", "bishop_discovery_leaves_queen_en_prise", {chess.E6: None, chess.D7: "q"}),
            ("f8f7", "f8f7", "king_evades_check_and_backs_queen_off_rook_file", {chess.E1: None, chess.F1: "R"}),
            ("e1e6", "e1e6", "rook_trades_for_queen", {chess.E6: None, chess.E7: "q"}),
            ("f7e6", "f7e6", "king_takes_undefended_rook", {chess.E6: "B", chess.H6: None}),
            ("h6f4", None, None, {}),
            ("c6e7", None, None, {}),
            ("d1e1", "d1e1", "rook_checks_forcing_king_back", {chess.E6: None, chess.F7: "k"}),
            ("e6d7", "e6f7", "king_evades_rook_check_and_guards_minor_and_pawn", {chess.F6: None}),
        ):
            if expected is None:
                board.push_uci(played)
                continue
            with self.subTest(ply=board.ply()):
                analysis = analyze(board)
                features = Features.from_analysis(analysis)
                if board.ply() != 44:
                    self.assertEqual(model.predict((move.uci() for move in analysis.moves), features).best_move, expected)
                self.assertIn(rule, features.moves[expected])
                if board.ply() == 47:
                    self.assertIn("evasion_leaves_queen_to_rook", features.moves["h8h6"])
                for match in analysis.matches:
                    if match.rule != rule or match.move.uci() != expected:
                        continue
                    if rule == "bishop_discovery_leaves_queen_en_prise":
                        checked = board.copy(stack=False)
                        checked.push(match.move)
                        self.assertEqual({line[1] for line in match.lines}, set(checked.legal_moves))
                    for line in match.lines:
                        position = board.copy(stack=False)
                        for move in line:
                            self.assertIn(move, position.legal_moves)
                            position.push(move)
                if control:
                    edited = board.copy(stack=False)
                    for square, symbol in control.items():
                        edited.set_piece_at(square, chess.Piece.from_symbol(symbol) if symbol else None)
                    self.assertTrue(edited.is_valid())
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
