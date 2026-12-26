"""Shared assertions for dataset rules and their fitted policy regressions."""

from pathlib import Path
import unittest

import chess

from dataloader import replay
from predictor import Features, load_readout
from rules import analyze


class QueueCase(unittest.TestCase):
    def assertFeature(self, board, candidate, feature, control=None):
        """Check evidence and legal witnesses even while a readout is stale."""
        move = board.parse_uci(candidate)
        analysis = analyze(board)
        matching = [m for m in analysis.matches if m.rule == feature]
        self.assertIn(move, [m.move for m in matching], feature)
        for match in matching:
            for line in match.lines:
                position = board.copy(stack=False)
                for step in line:
                    self.assertIn(step, position.legal_moves)
                    position.push(step)

        if control:
            edited = board.copy(stack=False)
            edited.ep_square = None
            for square, symbol in control.items():
                edited.set_piece_at(square, chess.Piece.from_symbol(symbol) if symbol else None)
            self.assertTrue(edited.is_valid(), edited.fen())
            self.assertNotIn(move, [m.move for m in analyze(edited).matches if m.rule == feature], feature)
        return analysis

    def assertQueueLine(self, locator, cases):
        """Replay a sequence of (played UCI, predicted UCI, feature ID, control edits)."""
        board = replay(locator)
        model = load_readout(Path(__file__).resolve().parents[1] / "results" / "queue-readout.json")
        for played, expected, feature, control in cases:
            with self.subTest(ply=board.ply(), feature=feature):
                analysis = self.assertFeature(board, expected, feature, control)
                features = Features.from_analysis(analysis)
                self.assertIn(feature, features.moves[expected])
                prediction = model.predict((move.uci() for move in analysis.moves), features)
                self.assertEqual(prediction.best_move, expected)
            if played:
                board.push_uci(played)

    def assertWitness(self, board, candidate, feature, line, control=None):
        """Check that the feature actually supplies the expected legal continuation."""
        from rules.geometry import line_san

        analysis = self.assertFeature(board, candidate, feature, control)
        witnesses = {line_san(board, steps) for match in analysis.matches
                     if match.rule == feature and match.move.uci() == candidate for steps in match.lines}
        self.assertIn(line, witnesses)
        return witnesses

    def assertChoices(self, examples):
        """Check overall choices, including edits that should reverse a preference."""
        model = load_readout(Path(__file__).resolve().parents[1] / "results" / "queue-readout.json")
        for locator, edits, expected in examples:
            with self.subTest(locator=locator, edits=edits, expected=expected):
                board = replay(locator)
                if edits:
                    board.clear_stack()
                    board.ep_square = None
                    for start, end in edits:
                        piece = board.remove_piece_at(start)
                        self.assertIsNotNone(piece)
                        board.set_piece_at(end, piece)
                    self.assertTrue(board.is_valid(), board.fen())
                analysis = analyze(board)
                moves = (m.uci() for m in analysis.moves)
                prediction = model.predict(moves, Features.from_analysis(analysis))
                self.assertEqual(prediction.best_move, board.parse_san(expected).uci())
