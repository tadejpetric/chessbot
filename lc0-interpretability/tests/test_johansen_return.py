"""The second Carlsen–Johansen game includes two different knight forks."""

import chess

from dataloader import replay
from tests.queue_case import QueueCase


class JohansenReturnTests(QueueCase):
    def test_pawn_protected_knight_changes_the_retreat_and_break(self):
        self.assertQueueLine("master-00016:6", [
            ("c3e2", "c3e2", "knight_evades_supported_intruder_covering_pawn_advance",
             {chess.D5: None, chess.D6: "p"}),
            (None, "f7f6", "f_pawn_hits_advanced_e_pawn_with_central_knight_recapture",
             {chess.E4: None, chess.C5: "n"}),
        ])

    def test_opposing_pawns_take_the_two_minor_pieces(self):
        feature = "edge_pawn_counterattacks_knight_when_bishop_chased"
        board = replay("master-00016:21")
        analysis = self.assertFeature(board, "h5h4", feature, {chess.G3: None, chess.E4: "N"})
        self.assertFeature(board.mirror(), "h4h5", feature)
        line, = next(m.lines for m in analysis.matches if m.rule == feature)
        self.assertEqual([m.uci() for m in line], ["h5h4", "h3g4", "h4g3"])

    def test_a_pawn_supports_knight_fork_and_rook_replies(self):
        self.assertQueueLine("master-00016:33", [
            ("c5b3", "c5b3", "chased_knight_forks_corner_rook_under_a_pawn_cover",
             {chess.A4: None, chess.A5: "p"}),
            (None, "a1b1", "corner_rook_escapes_fork_attacking_knight_and_covering_minor",
             {chess.C1: None, chess.D2: "B"}),
        ])

    def test_queen_supports_the_bishop_check_and_rules_out_rook_capture(self):
        self.assertQueueLine("master-00016:42", [
            ("e2h5", "e2h5", "bishop_checks_along_queen_ray_with_checking_recapture",
             {chess.D1: None, chess.E1: "Q"}),
            (None, "e8f8", "king_evades_bishop_check_avoiding_fork_and_rook_exchange",
             {chess.D1: None, chess.E1: "Q"}),
        ])

    def test_connected_rooks_affect_the_order_of_attacks(self):
        self.assertQueueLine("master-00016:46", [
            ("g6h8", "c4c5", "pawn_tempo_against_queen_backed_by_connected_rooks", {chess.D8: None}),
            ("d8h8", "d8h8", "unrecapturable_piece_capture", None),
            (None, "d1a4", "queen_takes_edge_pawn_attacking_undefended_knight", {chess.A5: None}),
        ])

    def test_knight_covers_check_after_forced_block(self):
        board = replay("master-00016:56")
        feature = "queen_check_forces_block_for_knight_tempo"
        edit = {chess.E6: None, chess.E5: "p"}
        analysis = self.assertFeature(board, "h5e8", feature, edit)
        self.assertFeature(board.mirror(), "h4e1", feature)
        lines = next(m.lines for m in analysis.matches if m.rule == feature)
        for move in ("h5e8", "e7d8", "e4c5"):
            board.push_uci(move)
        self.assertEqual({line[3] for line in lines}, set(board.legal_moves))
        kinds = []
        for line in lines:
            self.assertEqual([m.uci() for m in line[:3]], ["h5e8", "e7d8", "e4c5"])
            end = board.copy(stack=False)
            for move in line[3:-1]:
                end.push(move)
            kinds.append(end.piece_type_at(line[-1].to_square))
            end.push(line[-1])
            self.assertFalse(any(end.generate_legal_captures(to_mask=chess.BB_SQUARES[line[-1].to_square])))
        self.assertEqual(kinds.count(chess.QUEEN), 16)
        self.assertEqual(kinds.count(chess.BISHOP), 6)

    def test_bishop_defense_on_the_checking_square(self):
        board = replay("master-00016:58")
        feature = "knight_attacks_queen_covering_check_to_win_pinned_piece"
        edit = {chess.E6: None, chess.E5: "p"}
        self.assertFeature(board, "e4c5", feature, edit)
        board.set_piece_at(chess.E5, board.remove_piece_at(chess.E6))
        for move in ("e4c5", "a4c4", "e8d7"):
            board.push_uci(move)
        self.assertIn(chess.Move.from_uci("f5d7"), board.legal_moves)
        self.assertFeature(replay("master-00016:60"), "e8d7",
                           "knight_backed_queen_check_drives_king_off_pinned_piece", edit)
