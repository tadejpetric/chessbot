import chess

from dataloader import replay
from predictor import Features
from tests.queue_case import QueueCase


class BreivikTests(QueueCase):
    def test_defender_stays_on_f3(self):
        board = replay("master-00013:14")
        feature = "knight_recovers_center_pawn_preserving_e_pawn_guard"
        analysis = self.assertFeature(board, "b5d4", feature, {chess.F3: None, chess.G1: "N"})
        self.assertNotIn(board.parse_uci("f3d4"), [m.move for m in analysis.matches if m.rule == feature])

    def test_queen_decoy_and_bishop_skewer(self):
        board = replay("master-00013:45")
        feature = "queen_capture_draws_queen_onto_forcing_bishop_skewer"
        attack = self.assertFeature(board, "c7b6", feature, {chess.B3: None, chess.A5: "n"})
        lines = next(m.lines for m in attack.matches if m.rule == feature)
        board.push_uci("c7b6")
        board.push_uci("f2b6")
        skewer = "bishop_checks_between_king_and_queen_forcing_queen_loss"
        follow = self.assertFeature(board, "e7c5", skewer, {chess.B3: None, chess.A5: "n"})
        self.assertFeature(board.mirror(), "e2c4", skewer)
        self.assertEqual(tuple(line[2:] for line in lines), next(m.lines for m in follow.matches if m.rule == skewer))
        board.push_uci("e7c5")
        self.assertEqual({line[-2] for line in lines}, set(board.legal_moves))
        self.assertEqual({line[-1].uci() for line in lines}, {"c5b6", "b3c5"})

    def test_knight_fork_with_and_without_rooks(self):
        board = replay("master-00013:51")
        feature = "knight_attacks_both_ends_of_pawn_chain_with_recaptures"
        attack = self.assertFeature(board, "c5d3", feature, {chess.D8: None, chess.E8: "r"})
        self.assertFeature(board.mirror(), "c4d6", feature, {chess.D2: None, chess.E2: "R"})
        lines = next(m.lines for m in attack.matches if m.rule == feature and m.move.uci() == "c5d3")
        self.assertEqual({tuple(m.uci() for m in line) for line in lines}, {
            ("c5d3", "e2d3", "d7d3", "d1d3", "d8d3"),
            ("c5d3", "d1d3", "d7d3", "e2d3", "d8d3"),
        })
        ending = replay("master-00013:55")
        self.assertFeature(ending, "c5d3", feature, {chess.F4: None, chess.F5: "P"})

    def test_interposition_and_pawn_break(self):
        self.assertFeature(replay("master-00013:41"), "g7g6",
                           "shelter_interposition_contests_bishop_backed_pawn_break",
                           {chess.D3: None, chess.C4: "B"})
        self.assertFeature(replay("master-00013:42"), "f4f5",
                           "pawn_break_draws_blocker_off_bishop_line_to_rook",
                           {chess.D7: None, chess.D8: "r"})

    def test_minor_piece_exchange_exposes_front_pawn(self):
        feature = "bishop_trade_doubles_pawns_with_knight_capture"
        self.assertFeature(replay("master-00013:59"), "c6f3", feature, {chess.D3: None, chess.C5: "n"})

    def test_bishop_escape_counts_shared_flights_once(self):
        board = replay("master-00013:66")
        board.set_piece_at(chess.B2, chess.Piece.from_symbol("n"))
        feature = "bishop_escapes_knight_covering_its_flights"
        analysis = self.assertFeature(board, "c4b5", feature)
        # Both knights reach c4 and d3. The other squares are a4, c6 and d7.
        self.assertEqual(Features.from_analysis(analysis).moves["c4b5"][feature], 5)
