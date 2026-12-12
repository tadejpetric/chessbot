"""Pawn breaks and clearance of the second rank in Carlsen–Hermansson."""

from pathlib import Path

import chess

from dataloader import replay
from predictor import Features, load_readout
from rules import analyze
from rules.geometry import exchange_on, line_san, play
from tests.queue_case import QueueCase


class HermanssonTests(QueueCase):
    def witness(self, ply, candidate, feature, control, expected):
        board = replay(f"master-00021:{ply}")
        analysis = self.assertFeature(board, candidate, feature, control)
        lines = {line_san(board, line) for match in analysis.matches
                 if match.rule == feature and match.move.uci() == candidate for line in match.lines}
        self.assertEqual(lines, expected)
        return board

    def test_pawn_exchange_clears_different_knight_routes(self):
        self.witness(11, "c6c5", "c_pawn_break_clears_two_knight_routes_against_advanced_chain",
                     {chess.C2: None, chess.C3: "P"}, {"c5 dxc5 Nec6", "c5 dxc5 Nbc6"})
        unblocked = {chess.E7: None, chess.C6: "n"}
        self.witness(12, "d4c5", "d_pawn_takes_c_pawn_while_knight_blocks_bishop_recapture",
                     unblocked, {"dxc5"})
        self.witness(14, "d4c5", "d_pawn_exchanges_to_clear_central_knight_attack_on_bishop",
                     unblocked, {"dxc5 Nxc5 Nd4"})

    def test_bishop_exchanges_and_knight_fork(self):
        self.witness(26, "f3e4", "central_bishop_trade_releases_d_pawn_with_queen_recapture",
                     {chess.D2: None, chess.F2: "Q"}, {"Bxe4 dxe4 d5 exd5 Qxd5"})
        self.witness(27, "e4f3", "bishop_trade_leaves_b_pawn_exposed_after_queen_recapture",
                     {chess.B6: None, chess.D8: "q"}, {"Bxf3 Qxf3 Qxb2"})
        fork = "knight_recapturing_f_pawn_can_fork_queen_and_bishop_after_pass"
        for ply in (31, 33):
            board = self.witness(ply, "f7f6", fork, {chess.H2: None, chess.H3: "P"}, {"f6 exf6 Nxf6"})
            board.push_san("f6")
            board.push_san("exf6")
            board.push_san("Nxf6")
            board.push_san("Nc3")
            board.push_san("Nxg4")
            self.assertTrue({chess.F2, chess.E3} <= set(board.attacks(chess.G4)))

    def test_connecting_the_rooks_also_backs_the_other_knight(self):
        for ply in (36, 38):
            self.witness(ply, "b1a3", "knight_links_rooks_and_backs_knight_on_invaded_rank",
                         {chess.C2: None, chess.D2: "N"}, {"Nba3 Qxa1 Rxa1", "Nba3 Rxc2 Nxc2"})

    def test_queen_line_controls_start_and_finish_of_exchange(self):
        first = "rook_takes_knight_with_safe_queen_recapture_against_rook"
        last = "queen_takes_attacking_rook_safely_in_preference_to_other_rook"
        open_line = {chess.D2: None, chess.F3: "N"}
        for ply, candidate, feature, expected in (
            (39, "c6c2", first, {"Rxc2 Rxc2 Qxc2"}),
            (41, "b2c2", last, {"Qxc2"}),
        ):
            board = self.witness(ply, candidate, feature, open_line, expected)
            board.set_piece_at(chess.F3, board.remove_piece_at(chess.D2))
            board.set_piece_at(chess.G3, board.remove_piece_at(chess.F2))
            self.assertTrue(board.is_valid())
            self.assertFeature(board, candidate, feature)
        # Different file, rank, color and material. A pawn now screens the defending queen.
        other = chess.Board("4r2k/8/8/3Qn1pq/8/8/8/K3R3 w - - 0 1")
        self.assertTrue(other.is_valid())
        self.assertFeature(other, "e1e5", first, {chess.G5: None, chess.G4: "p"})
        self.assertEqual(exchange_on(other, chess.E5)[0], 3)

    def test_opening_the_line_changes_the_choice_at_both_ends(self):
        model = load_readout(Path(__file__).resolve().parents[1] / "results" / "queue-readout.json")

        def choice(board):
            analysis = analyze(board)
            features = Features.from_analysis(analysis)
            return model.predict((m.uci() for m in analysis.moves), features).best_move

        doubling = "prepare_or_double_rooks_against_doubly_defended_knight"
        self.assertFeature(replay("master-00021:37"), "c8c6", doubling, {chess.F2: None, chess.G3: "Q"})
        for ply, capture, alternative in ((39, "c6c2", "f8c8"), (41, "b2c2", "b2a1")):
            board = replay(f"master-00021:{ply}")
            self.assertEqual(choice(board), capture)
            board.set_piece_at(chess.F3, board.remove_piece_at(chess.D2))
            self.assertEqual(choice(board), alternative)
            if ply == 39:
                self.assertFeature(board, alternative, doubling, {chess.F2: None, chess.G3: "Q"})
            board.set_piece_at(chess.G3, board.remove_piece_at(chess.F2))
            self.assertEqual(choice(board), capture)

    def test_knight_clearance_answers_both_captures_of_the_knight(self):
        feature = "knight_attacks_queen_and_uncovers_queen_attack_on_rook"
        board = self.witness(40, "d2c4", feature, {chess.F2: None, chess.G3: "Q"},
                             {"Nc4 Rxc4 Qxb2", "Nc4 dxc4 Qxc2 Qxc2 Rxc2"})
        self.assertFeature(board.mirror(), "d7c5", feature)
        self.assertFeature(board, "d2c4", feature, {chess.C1: None, chess.E1: "R"})
        child = play(board, board.parse_san("Nc4"))
        # Black can decline both captures and take the queen instead.
        self.assertTrue(child.is_legal(chess.Move.from_uci("c2f2")))

    def test_two_ways_to_reinforce_g_pawn(self):
        self.assertQueueLine("master-00021:50", [
            ("g2f3", "g2f3", "queen_evades_invading_rook_behind_f_pawn_covering_g_pawn",
             {chess.C2: None, chess.C3: "r"}),
            ("h7h5", "g6d3", "queen_pins_bishop_while_rook_attacks_both_edge_pawns",
             {chess.E3: None, chess.C1: "B"}),
            (None, "h2h3", "h_pawn_reinforces_g_pawn_under_queen_pressure", {chess.H5: None, chess.H7: "p"}),
        ])
        self.witness(52, "h2h3", "h_pawn_reinforces_g_pawn_under_queen_pressure",
                     {chess.G6: None, chess.D3: "q"}, {"h3 hxg4 hxg4", "h3 Qxg4+ hxg4"})
        for ply in (56, 60):
            self.witness(ply, "f4f5", "queen_and_g_pawn_back_f_pawn_attack_on_queen",
                         {chess.G4: None, chess.G3: "P"}, {"f5 exf5 Qxf5 Qxf5 gxf5"})

    def test_file_entry_and_knight_retreats(self):
        self.witness(62, "c1a3", "bishop_escapes_queen_offering_trade_to_attack_edge_pawn",
                     {chess.F3: None, chess.E2: "Q"}, {"Ba3 Bxa3 Qxa3"})
        self.witness(64, "f3c3", "queen_guards_center_aiming_between_knight_and_pawn_on_seventh",
                     {chess.D7: None, chess.B6: "n"}, {"Qc3 Nf8 Qc7", "Qc3 Nb8 Qc7", "Qc3 Nb8 Qc8+"})
        self.witness(65, "d7f8", "knight_returns_beside_king_covering_e_pawn_and_g_pawn_advance",
                     {chess.G5: None, chess.G4: "P"}, {"Nf8 g6 Nxg6"})
        self.witness(66, "g5g6", "g_pawn_offer_lets_queen_attack_knight_and_cover_bishop",
                     {chess.F4: None, chess.C1: "B"}, {"g6 Nxg6 Qg4 Nxf4 Qxf4", "g6 Nxg6 Qg3 Nxf4 Qxf4"})
