"""Center control and the f-file attack in Carlsen–Vegh."""

import chess

from dataloader import replay
from rules import analyze
from rules.geometry import line_san, material_gain
from tests.queue_case import QueueCase


class VeghTests(QueueCase):
    def test_sicilian_pawn_placement_changes_knight_development(self):
        feature = "queen_knight_covers_unprotected_king_pawn_advance_after_c_for_d"
        before = replay("master-00018:9")
        other = replay("master-00012:9")
        edits = {chess.D7: None, chess.D6: "p", chess.E6: None, chess.E7: "p"}
        self.assertFeature(before, "b8c6", feature, edits)
        self.assertFeature(before.mirror(), "b1c3", feature)
        changed = before.copy()
        for square, symbol in edits.items():
            changed.set_piece_at(square, chess.Piece.from_symbol(symbol) if symbol else None)
        self.assertEqual(changed.board_fen(), other.board_fen())
        self.assertQueueLine("master-00018:9", [(None, "b8c6", feature, None)])
        self.assertQueueLine("master-00012:9", [
            (None, "a7a6", "a_pawn_denies_bishop_and_central_knight_entry", None),
        ])

    def test_pin_and_opening_of_queen_file(self):
        self.assertFeature(replay("master-00018:12"), "f1d3",
                           "king_bishop_covers_pawn_with_pinned_knight_and_queen_on_f_pawn",
                           {chess.B4: None, chess.E7: "b"})
        self.assertFeature(replay("master-00018:15"), "b4c3",
                           "bishop_takes_knight_doubling_pawns_and_uncovering_other_knight",
                           {chess.B6: None, chess.D8: "q"})

    def test_a_deflecting_fork_can_allow_capture(self):
        feature = "edge_knight_fork_deflects_screen_in_front_of_queen"
        board = replay("master-00012:42")
        analysis = self.assertFeature(board, "a3c4", feature, {chess.D1: None, chess.E1: "R"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Nc4 Bxc4 Qxd8 Rxd8 Rxd8")
        for ply in (49, 53):
            root = replay(f"master-00018:{ply}")
            evidence = [e.rule for e in analyze(root).matches if str(e.move) == "h7g5"]
            self.assertNotIn(feature, evidence)
            self.assertNotIn("edge_knight_forks_rook_and_center_pawn", evidence)

    def test_do_not_assume_queen_trade(self):
        self.assertFeature(replay("master-00008:36"), "d1d4",
                           "queen_takes_center_pawn_offering_bishop_recapture")
        board = replay("master-00018:37")
        feature = "queen_takes_center_pawn_but_loses_material_to_another_exchange"
        analysis = self.assertFeature(board, "c6e4", feature)
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(witness.lines[0][1].uci(), "d3e4")
        self.assertNotIn("queen_takes_center_pawn_offering_bishop_recapture",
                         [e.rule for e in analysis.matches if e.move == witness.move])

    def test_b_pawn_denies_entry_while_king_is_on_h_file(self):
        self.assertFeature(replay("master-00018:41"), "b6b5",
                           "b_pawn_denies_bishop_entry_while_h_pawn_is_pinned",
                           {chess.H8: None, chess.G8: "k"})

    def test_attack_on_shelter_pawns(self):
        self.assertFeature(replay("master-00018:44"), "g5h6",
                           "chased_bishop_takes_h_pawn_opening_rook_check_after_recapture",
                           {chess.F3: None, chess.F2: "R"})
        self.assertQueueLine("master-00018:57", [
            ("c6e4", "c6c4", "queen_takes_bishop_guarding_f_pawn_and_attacking_knight",
             {chess.F3: None, chess.A3: "R"}),
            (None, "f3f7", "rook_takes_f_pawn_threatening_queen_mate_with_bishop_recapture",
             {chess.G3: None, chess.H4: "Q"}),
        ])

    def test_rook_trade_clears_fork_after_bishop_recapture(self):
        board = replay("master-00018:65")
        feature = "rook_trade_clears_knight_fork_with_material_gain_after_every_reply"
        analysis = self.assertFeature(board, "f8f2", feature, {chess.H7: None, chess.G5: "n"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        fork = replay("master-00018:67")
        fork.push_uci("h7f8")
        self.assertEqual({line[3] for line in witness.lines}, set(fork.legal_moves))
        self.assertEqual(len(witness.lines), 40)
        for line in witness.lines:
            self.assertEqual(line[:3], tuple(fork.move_stack[-3:]))
            position = fork.copy(stack=False)
            gain = 0
            for move in line[3:]:
                gain += material_gain(position, move) * (1 if position.turn == board.turn else -1)
                position.push(move)
            self.assertGreaterEqual(gain, 3)
        self.assertFeature(board.mirror(), "f1f7", feature)
