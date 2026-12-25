"""Local captures and threats are shared by all phases of the game."""

import chess

from dataloader import replay
from rules import analyze
from rules.geometry import line_san
from rules.material.exchange_balance import exchange_balance
from tests.queue_case import QueueCase


class ExchangeTests(QueueCase):
    def evidence(self, board, san):
        candidate = board.parse_san(san)
        return {match.rule: match for match in analyze(board, (exchange_balance,)).matches
                if match.move == candidate}

    def test_return_capture_depends_on_actual_history(self):
        for ply, san in ((20, "fxe3"), (25, "Bxf6"), (42, "Rxf1"), (61, "Qxf8")):
            with self.subTest(ply=ply):
                board = replay(f"master-00025:{ply}")
                facts = self.evidence(board, san)
                self.assertIn("immediate_recapture_without_local_loss", facts)
                no_history = self.evidence(board.copy(stack=False), san)
                self.assertEqual(facts.keys() - no_history.keys(), {"immediate_recapture_without_local_loss"})

    def test_en_passant_loss_is_off_the_landing_square(self):
        board = chess.Board("7k/8/8/8/4p3/8/5P2/7K w - - 0 1")
        key = "local_exchange_costs_pawn"
        fact = self.evidence(board, "f4")[key]
        self.assertEqual(line_san(board, fact.lines[0]), "f4 exf3")
        board.set_piece_at(chess.G2, chess.Piece(chess.PAWN, chess.WHITE))
        self.assertNotIn(key, self.evidence(board, "f4"))

    def test_escape_and_cover_are_distinct(self):
        board = replay("master-00025:25")
        self.assertIn("move_piece_out_of_losing_exchange", self.evidence(board, "Bxf6"))
        self.assertIn("neutralize_losing_exchange_for_other_piece", self.evidence(board, "Rxf6"))
        self.assertIn("leave_more_valuable_piece_exposed", self.evidence(board, "Kh8"))

    def test_rook_escapes_onto_open_file(self):
        board = replay("master-00014:76")
        for square in (chess.F2, chess.F3, chess.F4):
            self.assertFeature(board, "d1f1", "rook_escapes_losing_exchange_onto_open_file", {square: "P"})

    def test_rook_capture_exposes_a_more_valuable_queen(self):
        board = replay("master-00019:70")
        key = "leave_more_valuable_piece_exposed"
        fact = self.evidence(board, "Rxf1")[key]
        self.assertEqual(line_san(board, fact.lines[0]), "Rxf1 Qxe3+")
        self.assertNotIn(key, self.evidence(board, "Kh2"))
        board.set_piece_at(chess.E3, chess.Piece(chess.BISHOP, chess.WHITE))
        self.assertNotIn(key, self.evidence(board, "Rxf1"))

    def test_center_pressure_depends_on_the_full_exchange(self):
        board = replay("master-00005:6")
        pressure = "bishop_develops_against_sole_knight_defender"
        self.assertFalse(any(m.rule == pressure for m in analyze(board).matches))
        board.remove_piece_at(chess.D1)
        self.assertFeature(board, "f1b5", pressure)

        board = replay("master-00004:36")
        advance = "queen_backed_d_pawn_evades_c_pawn"
        self.assertFalse(any(m.rule == advance for m in analyze(board).matches))
        board.set_piece_at(chess.E5, board.remove_piece_at(chess.E6))
        self.assertFeature(board, "d4d5", advance)

    def test_pawn_chase_threatens_a_real_capture(self):
        board = replay("master-00025:32")
        feature = "pawn_chases_minor_with_material_threat"
        fact = self.evidence(board, "b5")[feature]
        self.assertIn(("target", chess.C6), fact.bindings)
        self.assertFeature(board, "b4b5", feature, {chess.C6: None, chess.E7: "n"})
        # The b-pawn attacks the knight but would uncover a rook check.
        pinned = chess.Board("1r5k/8/2n5/8/1P6/8/8/1K6 w - - 0 1")
        self.assertNotIn(feature, self.evidence(pinned, "b5"))

    def test_no_credit_for_preserving_a_threat_already_available(self):
        board = replay("master-00025:42")
        self.assertNotIn("attack_rook_with_material_threat", self.evidence(board, "Kg2"))

    def test_central_break_would_drop_the_queen(self):
        board = replay("master-00025:31")
        key = "queen_loss_exceeds_compensation_by_four_or_more"
        self.assertEqual(line_san(board, self.evidence(board, "e5")[key].lines[0]), "e5 Nxb6 axb6")
        self.assertNotIn(key, self.evidence(board, "Qd8"))

    def test_pawn_counterattack_checks_the_material_recovery(self):
        board = replay("master-00013:5")
        key = "counterpawn_can_match_piece_capture_and_recover_pawn"
        analysis = self.assertFeature(board, "d5d4", key, {chess.C3: None, chess.A3: "N"})
        witness, = [e for e in analysis.matches if e.rule == key]
        lines = {line_san(board, line) for line in witness.lines}
        self.assertIn("d4 exf6 dxc3 bxc3 gxf6", lines)
        self.assertTrue(any(line.startswith("d4 exf6 dxc3 fxg7 cxd2+ ") and line.endswith(" Bxg7")
                            for line in lines))
        self.assertFeature(board.mirror(), "d4d5", key)
        # Without either pawn or the queen on the d8-f6 diagonal, bxc3 wins a pawn.
        self.assertFeature(board, "d5d4", key, {chess.E7: None, chess.G7: None, chess.D8: None})

    def test_pawn_chase_can_abandon_another_pawn(self):
        feature = "withdraw_defender_losing_pawn"
        for ply in (14, 20):
            board = replay(f"master-00027:{ply}")
            fact = self.evidence(board, "e5")[feature]
            self.assertEqual(line_san(board, fact.lines[0]), "e5 Nxd5")
            self.assertFeature(board.mirror(), "e5e4", feature)
        board = replay("master-00027:14")
        self.assertFeature(board, "e4e5", feature, {chess.D2: None, chess.C1: "B"})
        # The queen protects the same pawn from b3 until Nc4 blocks the diagonal.
        self.assertNotIn(feature, self.evidence(replay("master-00027:16"), "e5"))
        self.assertFeature(replay("master-00027:20"), "e4e5", feature, {chess.C4: None, chess.E3: "N"})

    def test_knight_escape_threatens_the_queen(self):
        feature = "escape_losing_exchange_with_tempo_on_queen"
        board = replay("master-00027:18")
        self.assertFeature(board, "a3c4", feature, {chess.B6: None, chess.C7: "q"})
        self.assertFeature(board, "a3c4", feature, {chess.B4: None, chess.B5: "p"})
        self.assertFeature(replay("master-00027:29"), "f6d5", feature, {chess.E5: None, chess.E4: "P"})

    def test_en_passant_stops_a_pawn_attack_only_when_legal(self):
        board = chess.Board("4k3/8/8/2q5/4p3/8/3P4/3RR2K w - - 0 1")
        self.assertFeature(board, "d2d4", "attack_queen_with_material_threat", {chess.E1: None})
        board = replay("master-00027:35")
        facts = self.evidence(board, "d5")
        self.assertNotIn("attack_queen_with_material_threat", facts)
        self.assertNotIn("pawn_chases_minor_with_material_threat", facts)
        board.push_san("d5")
        self.assertTrue(board.is_en_passant(board.parse_san("exd6")))
