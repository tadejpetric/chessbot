"""Legal alternatives must retain the game history and stay outside the fit."""

import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import chess

from corpus import open_store, policy_input
from predictor import Prediction
from variation_probe import alternatives, evaluate


class VariationProbeTests(unittest.TestCase):
    def setUp(self):
        # The in-memory store only needs a stable file identity for these synthetic labels.
        self.db = open_store(":memory:", Path(__file__))
        self.addCleanup(self.db.close)
        self.db.execute("INSERT INTO games VALUES (?,?,?,?,?)",
                        ("id", "sample", chess.STARTING_FEN, "c2c4 e7e5 b1c3", "train"))
        self.board = chess.Board()
        self.board.push_san("c4")
        # This is a sparse collection. The first ply has no label.
        self.add_label(1, {"e7e5": .60, "c7c5": .15, "g8f6": .25})
        self.board.push_san("e5")
        self.add_label(2, {"b1c3": .25, "g1f3": .75})

    def add_label(self, ply, policy):
        key = policy_input(self.board)[0]
        self.db.execute("INSERT INTO labels VALUES (?,?)", (key, json.dumps({"policy": policy})))
        self.db.execute("INSERT INTO samples VALUES (?,?,?)", ("id", ply, key))

    def test_strongest_alternative_preserves_history_and_never_changes_the_main_line(self):
        choices = list(alternatives(self.db, ["sample", "sample"]))
        self.assertEqual([ply for _, ply, *_ in choices], [1, 2])
        self.assertEqual([[m.uci() for m in b.move_stack] for _, _, b, *_ in choices],
                         [["c2c4", "g8f6"], ["c2c4", "e7e5", "g1f3"]])
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM labels").fetchone()[0], 2)

    def test_exclude_an_existing_input_even_when_it_belongs_to_another_sample(self):
        self.board.push_san("Nf3")
        self.db.execute("INSERT INTO labels VALUES (?,?)", (policy_input(self.board)[0], "{}"))
        self.assertEqual([ply for _, ply, *_ in alternatives(self.db, ["sample"])], [1])
        with self.assertRaisesRegex(ValueError, "No collected game"):
            list(alternatives(self.db, ["unknown"]))

    def test_forced_replies_do_not_inflate_agreement(self):
        board = chess.Board("8/8/8/8/8/2k5/2r5/K7 b - - 0 1")
        self.db.execute("INSERT INTO games VALUES (?,?,?,?,?)",
                        ("end", "ending", board.fen(), "c2a2", "test"))
        policy = {"c2a2": .6, "c2c1": .4}
        key = policy_input(board)[0]
        self.db.execute("INSERT INTO labels VALUES (?,?)", (key, json.dumps({"policy": policy})))
        self.db.execute("INSERT INTO samples VALUES (?,?,?)", ("end", 0, key))
        board.push_san("Rc1+")
        self.assertEqual(list(board.legal_moves), [board.parse_san("Ka2")])
        self.assertEqual(list(alternatives(self.db, ["ending"])), [])

    def test_evaluate_the_reply_and_count_close_calls_separately(self):
        model = Mock()
        with patch("variation_probe.label_position") as teacher:
            teacher.side_effect = [Prediction({"d2d4": .51, "b1c3": .49}, [], None),
                                   Prediction({"b8c6": .7, "d7d6": .3}, [], None)]
            model.predict.side_effect = [Prediction({"b1c3": 1.}, [], None), Prediction({"b8c6": 1.}, [], None)]
            self.assertEqual(evaluate(self.db, ["sample"], None, model),
                             {"positions": 2, "exact": 1, "within_three_points": 2})
