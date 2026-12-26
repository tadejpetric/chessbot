"""Development, queen pursuit and exchanges on the half-open file."""

import chess

from dataloader import replay
from rules.geometry import line_san
from tests.queue_case import QueueCase


class CatalanTests(QueueCase):
    def test_check_induces_block_on_square_both_knights_can_use(self):
        board = replay("master-00028:7")
        feature = "bishop_check_draws_bishop_onto_knight_development_square"
        analysis = self.assertFeature(board, "f8b4", feature, {chess.F3: None, chess.G1: "N"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Bb4+ Bd2 Be7")

    def test_castle_keeps_the_queen_route_to_the_offered_pawn(self):
        board = replay("master-00028:10")
        feature = "castle_preserving_queen_route_to_gambit_pawn"
        analysis = self.assertFeature(board, "e1g1", feature, {chess.B1: None, chess.C3: "N"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual([line_san(board, line) for line in witness.lines], ["O-O dxc4 Qc2", "Nc3"])

    def test_pawn_chase_and_edge_lever(self):
        board = replay("master-00028:13")
        prep = "prepare_supported_double_push_after_queen_takes_pawn"
        self.assertFeature(board, "a7a6", prep, {chess.C8: None, chess.D7: "b"})
        board.push_san("a6")
        lever = "edge_lever_preempts_queen_chase_by_exposing_rook"
        analysis = self.assertFeature(board, "a2a4", lever, {chess.A6: None, chess.A7: "p"})
        witness, = [e for e in analysis.matches if e.rule == lever]
        self.assertEqual([line_san(board, line) for line in witness.lines],
                         ["Qxc4 b5", "a4 b5 axb5 axb5 Rxa8"])
        self.assertFeature(board, "a2a4", lever, {chess.A8: None})
        self.assertFeature(board.mirror(), "a7a5", lever)
        board.push_san("Qxc4")
        self.assertFeature(board, "b7b5", "supported_double_push_chases_queen_freeing_bishop",
                           {chess.A6: None, chess.A7: "p"})

    def test_knight_develops_with_bishop_cover_and_chases_queen(self):
        board = replay("master-00028:19")
        self.assertFeature(board, "b8c6", "knight_screens_pawn_on_queen_file_with_chase_available",
                           {chess.B7: None, chess.C8: "b"})
        board.push_san("Nc6")
        board.push_san("Rd1")
        self.assertFeature(board, "c6b4", "bishop_supported_knight_chases_queen_off_pawn_file",
                           {chess.C2: None, chess.D2: "Q"})

    def test_knight_blocks_the_otherwise_available_queen_recapture(self):
        board = replay("master-00028:25")
        feature = "take_bishop_doubling_pawns_while_knight_blocks_queen"
        analysis = self.assertFeature(board, "d5f4", feature, {chess.D2: None, chess.B1: "N"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Nxf4 gxf4")
        self.assertFeature(board.mirror(), "d4f5", feature)

    def test_development_can_answer_a_queen_chase_four_plies_later(self):
        board = replay("master-00028:20")
        feature = "develop_knight_to_take_chaser_on_return_to_center"
        analysis = self.assertFeature(board, "b1c3", feature, {chess.C6: None, chess.B8: "n"})
        matches = [line_san(board, line) for e in analysis.matches if e.rule == feature for line in e.lines]
        self.assertIn("Nc3 Nb4 Qb3 Nbd5 Nxd5", matches)
        self.assertFeature(board.mirror(), "b8c6", feature)

    def test_competing_uses_of_a_queen_file(self):
        shift = {chess.C1: None, chess.B1: "Q"}
        for ply in (23, 27):
            self.assertFeature(replay(f"master-00028:{ply}"), "a8c8",
                               "rook_backs_double_push_against_center_on_opposing_queen_file", shift)
        board = replay("master-00028:30")
        feature = "knight_guards_pawn_between_queens_clearing_rook_file"
        self.assertFeature(board, "d2b3", feature, shift)
        self.assertFeature(board, "d2b3", feature, {chess.D1: None, chess.E1: "R"})

    def test_knight_capture_avoids_check_with_discovered_rook_attack(self):
        board = replay("master-00028:36")
        feature = "knight_capture_avoids_queen_check_unmasking_rook"
        analysis = self.assertFeature(board, "b3c5", feature, {chess.G2: None, chess.G1: "K"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual([line_san(board, line) for line in witness.lines], ["Nxc5", "Qxc5 Qb7+"])
        self.assertFeature(board, "b3c5", feature, {chess.C8: None, chess.A8: "r"})
