import chess

from dataloader import replay
from tests.queue_case import QueueCase


class HagbergTests(QueueCase):
    def test_knight_clearance_and_deflection(self):
        board = replay("master-00010:33")
        feature = "knight_check_clears_queen_ray_and_decoys_defender"
        analysis = self.assertFeature(board, "f4h3", feature, {chess.F6: None, chess.E6: "q"})
        self.assertFeature(board, "f4h3", feature, {chess.F3: None, chess.D2: "N"})
        self.assertFeature(board.mirror(), "f5h6", feature)
        line = next(m.lines[0] for m in analysis.matches if m.rule == feature)
        self.assertEqual([m.uci() for m in line], ["f4h3", "g2h3", "f6f3"])

    def test_preempt_checking_clearance(self):
        self.assertFeature(replay("master-00010:32"), "h3h4",
                           "pawn_evades_knight_clearance_under_knight_cover",
                           {chess.F6: None, chess.D8: "q"})

    def test_rook_defends_shelter_against_battery(self):
        self.assertFeature(replay("master-00010:39"), "e8e7",
                           "rook_guards_shelter_against_bishop_battery",
                           {chess.B3: None, chess.C2: "Q"})

    def test_rook_blocks_check_and_hits_queen(self):
        self.assertFeature(replay("master-00010:42"), "e3g3", "rook_blocks_check_attacking_queen",
                           {chess.G5: None, chess.H5: "q"})

    def test_rook_trade_with_two_recaptures(self):
        board = replay("master-00010:55")
        feature = "rook_offers_trade_with_bishop_and_queen_recaptures"
        analysis = self.assertFeature(board, "d6f6", feature, {chess.E7: None, chess.E8: "q"})
        self.assertFeature(board, "d6f6", feature, {chess.G7: None, chess.H7: "b"})
        lines = next(m.lines for m in analysis.matches if m.rule == feature)
        self.assertEqual({line[-1].uci() for line in lines}, {"g7f6", "e7f6"})
        self.assertFeature(replay("master-00010:61"), "c6f6", feature,
                           {chess.D8: None, chess.E8: "q"})

    def test_rook_exchange_keeps_pawn_support(self):
        self.assertFeature(replay("master-00010:58"), "f3f5",
                           "rook_takes_rook_instead_of_pawn_recapture", {chess.E4: None})

    def test_shelter_break_and_block(self):
        self.assertFeature(replay("master-00010:70"), "f3g4",
                           "bishop_blocks_break_against_queen_attacked_shelter",
                           {chess.G5: None, chess.G6: "p"})
        self.assertFeature(replay("master-00010:71"), "g5g4",
                           "pawn_backs_queen_check_forcing_king_to_back_rank",
                           {chess.H4: None, chess.E1: "q"})

    def test_competing_mating_attacks(self):
        board = replay("master-00010:72")
        feature = "queen_prepares_file_entry_with_mate_in_two_threat"
        threats = self.assertFeature(board, "b3e6", feature, {chess.F7: None, chess.F5: "R"})
        self.assertIsNone(next(m.strength for m in threats.matches if m.rule == feature))
        board.push_uci("b3e6")
        mate = "heavy_piece_check_forces_mate"
        attack = self.assertFeature(board, "h4h3", mate, {chess.E6: None, chess.B3: "Q"})
        self.assertFeature(board.mirror(), "h5h6", mate)
        self.assertEqual(attack.proof.rule, mate)
        line, = attack.proof.lines
        self.assertEqual([m.uci() for m in line], ["h4h3", "g2g1", "d2d1"])
        for move in line:
            board.push(move)
        self.assertTrue(board.is_checkmate())
