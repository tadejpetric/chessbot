"""The investigation loop can run while fitted weights are stale."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import chess

from corpus import locator_file
from dataloader import replay
import reasoning
from tests.queue_case import QueueCase


class WorkflowTests(QueueCase):
    def test_flank_pawn_control(self):
        board = replay("master-00001:2")
        self.assertEqual([move.uci() for move in board.move_stack], ["d2d4", "g8f6"])
        self.assertFeature(board, "c2c4", "flank_pawn_contests_center", {chess.F6: None, chess.H6: "n"})

    def test_inspect_evidence_without_readout(self):
        output = io.StringIO()
        with patch("sys.argv", ["reasoning.py", "--locator", "master-00001:2", "--evidence"]), redirect_stdout(output):
            self.assertEqual(reasoning.main(), 0)
        report = json.loads(output.getvalue())
        match = next(m for m in report["matches"] if m["rule"] == "flank_pawn_contests_center")
        self.assertEqual(match["move"], "c2c4")
        self.assertEqual(match["lines"], ["e4 Nxe4"])
        self.assertNotIn("policy_coefficient", match)

    def test_locator_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "locators.txt"
            path.write_text("# first game\nmaster-00001:2\n\nmaster-00001:4 # control\n")
            self.assertEqual(locator_file(path), [("master-00001", 2), ("master-00001", 4)])
            path.write_text("master-00001:2 g1f3,b1c3 # paired edit\nmaster-00001:4\n")
            self.assertEqual(locator_file(path, allow_edits=True),
                             [("master-00001", 2, "g1f3,b1c3"), ("master-00001", 4, "")])
            with self.assertRaises(argparse.ArgumentTypeError):
                locator_file(path)
            for invalid in ("# empty\n", "master-00001:-1", "master-00001:0\nbroken"):
                path.write_text(invalid)
                with self.assertRaises(argparse.ArgumentTypeError):
                    locator_file(path)
