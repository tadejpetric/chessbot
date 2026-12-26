"""When moving the right blocker matters more than reaching a square."""

from pathlib import Path

import chess

from dataloader import replay
from predictor import Features, load_readout
from rules import analyze
from rules.geometry import line_san
from tests.queue_case import QueueCase


class DiagonalScreen(QueueCase):
    def test_develop_before_recovering_the_pawn(self):
        board = replay("master-00033:4")
        name = "develop_knight_before_center_recovery_to_avoid_queen_chase"
        self.assertFeature(board, "g1f3", name, {chess.B8: None})
        self.assertFeature(board.mirror(), "g8f6", name)

    def test_defend_pawn_before_chasing_queen(self):
        name = "knight_guards_center_before_queen_chase"
        self.assertQueueLine("master-00033:10", [(None, "g1f3", name, {chess.C6: None, chess.B8: "n"})])
        board = replay("master-00033:10")
        analysis = self.assertFeature(board, "g1f3", name)
        lines = {line_san(board, line) for match in analysis.matches
                 if match.rule == name and match.move.uci() == "g1f3" for line in match.lines}
        self.assertIn("Nf3 Qxd4 Nxd4", lines)
        self.assertIn("Nc3 Qxd4 Qxd4 Nxd4", lines)
        self.assertFeature(board.mirror(), "g8f6", name)

    def test_unpin_with_recapture(self):
        board = replay("master-00033:14")
        name = "bishop_unpins_knight_attacking_queen"
        self.assertFeature(board, "c1d2", name, {chess.D5: None, chess.D8: "q"})
        self.assertFeature(board.mirror(), "c8d7", name)

    def test_pawn_and_bishop_threaten_different_knights(self):
        name = "center_push_attacks_knight_and_uncovers_bishop_on_another"
        self.assertFeature(replay("master-00033:22"), "d4d5", name, {chess.C6: None, chess.B8: "n"})
        self.assertFeature(replay("master-00033:24"), "d4d5", name, {chess.F6: None, chess.D7: "n"})

    def test_file_cleared_by_the_recapturing_pawn(self):
        board = replay("master-00033:26")
        name = "pawn_interposition_opens_rook_file_against_queen"
        analysis = self.assertFeature(board, "f2f3", name, {chess.G2: None, chess.G3: "P"})
        self.assertIn("f3 exf3 gxf3 Bxf3 Rdg1", [line_san(board, line) for match in analysis.matches
                                               if match.rule == name for line in match.lines])
        self.assertFeature(board.mirror(), "f7f6", name)

    def test_same_check_different_king_recapture(self):
        name = "knight_check_preserves_diagonal_screen"
        self.assertQueueLine("master-00033:37", [(None, "f2d3", name, {chess.D5: None, chess.D4: "P"})])
        board = replay("master-00033:37")
        self.assertFeature(board.mirror(), "f7d6", name)
        for check, can_retake in [("Nfd3+", True), ("Ned3+", False)]:
            with self.subTest(check=check):
                child = board.copy(stack=False)
                for san in (check, "Kb1", "Qf4", "Rxg7+"):
                    child.push_san(san)
                self.assertEqual(child.is_legal(chess.Move(chess.G8, chess.G7)), can_retake)
        board.set_piece_at(chess.D4, board.remove_piece_at(chess.C3))
        self.assertFeature(board, "f2d3", name, {chess.G5: None, chess.H5: "R"})

    def test_pawn_can_fork_both_attackers_and_screen_the_king(self):
        name = "pawn_fork_screens_shelter_from_bishop"
        board = replay("master-00033:39")
        analysis = self.assertFeature(board, "f7f6", name, {chess.E5: None, chess.D4: "B"})
        self.assertIn("f6 Rxg7+ Kxg7", [line_san(board, line) for match in analysis.matches
                                       if match.rule == name for line in match.lines])
        self.assertFeature(board.mirror(), "f2f3", name)

    def test_knight_choice_with_changed_support(self):
        model = load_readout(Path(__file__).resolve().parents[1] / "results" / "queue-readout.json")
        for ply, start, end, expected in [
            (10, chess.C6, chess.B8, "Nc3"),
            (37, chess.C3, chess.D4, "Nfd3+"),
            (37, chess.D5, chess.D4, "Ned3+"),
        ]:
            with self.subTest(ply=ply, expected=expected):
                board = replay(f"master-00033:{ply}").copy(stack=False)
                board.set_piece_at(end, board.remove_piece_at(start))
                self.assertTrue(board.is_valid())
                analysis = analyze(board)
                moves = (m.uci() for m in analysis.moves)
                prediction = model.predict(moves, Features.from_analysis(analysis))
                self.assertEqual(prediction.best_move, board.parse_san(expected).uci())
