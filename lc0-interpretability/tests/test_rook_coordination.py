"""King placement, checks, and outside passers with rooks and knights."""

import chess

from dataloader import replay
from rules.geometry import line_san
from tests.queue_case import QueueCase


class RookCoordinationTests(QueueCase):
    def test_king_steps_between_doubled_pawns(self):
        feature = "king_guards_both_doubled_pawns_against_knight"
        for ply in (44, 46, 48):
            board = replay(f"master-00028:{ply}")
            self.assertFeature(board, "g2f3", feature, {chess.F4: None})
            self.assertFeature(board, "g2f3", feature, {chess.D5: None, chess.F6: "n"})
            self.assertFeature(board.mirror(), "g7f6", feature)

    def test_seventh_rank_pin_and_step_out_of_checking_capture(self):
        board = replay("master-00028:62")
        self.assertFeature(board, "a8a7", "rook_pins_pawn_on_seventh_with_knight_pressure",
                           {chess.E5: None, chess.D3: "N"})
        board.push_san("Ra7")
        feature = "king_unpins_double_attacked_pawn_avoiding_rook_check"
        analysis = self.assertFeature(board, "g7g8", feature, {chess.E5: None, chess.D3: "N"})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(line_san(board, witness.lines[0]), "Kg8 Rxf7")
        board.push_san("Nh5")
        self.assertTrue(board.gives_check(board.parse_san("Rxf7+")))

    def test_reinforce_pawn_before_rook_attacks_on_other_wing(self):
        board = replay("master-00028:78")
        feature = "pawn_defends_loose_pawn_against_rook"
        self.assertFeature(board, "f2f3", feature, {chess.E4: None})
        self.assertFeature(board, "f2f3", feature, {chess.C4: None, chess.C3: "r"})
        board.push_san("f3")
        board.push_san("Rc3")
        self.assertFeature(board, "a7a4", "rook_joins_knight_against_pawn_covering_own_pawn",
                           {chess.A2: None})

    def test_passed_pawn_and_rook_offer_each_other_support(self):
        feature = "passed_pawn_runs_to_seventh_beside_rook"
        for ply, uci in ((86, "a2a4"), (88, "a4a5"), (92, "a5a6"), (94, "a6a7")):
            board = replay(f"master-00028:{ply}")
            self.assertFeature(board, uci, feature, {chess.B7: None, chess.C7: "R"})
        board = replay("master-00028:86")
        self.assertFeature(board, "a2a4", feature, {chess.A5: "p"})
        self.assertFeature(board, "a2a4", feature, {chess.B6: "p"})
        self.assertFeature(board.mirror(), "a7a5", feature)
        # On the last step a rook capture is legal, but would lose the exchange.
        board = replay("master-00028:94")
        for san in ("a7", "Rxa7", "Rxa7"):
            board.push_san(san)

    def test_chased_knight_can_defend_both_rook_targets(self):
        board = replay("master-00028:55")
        feature = "chased_knight_regroups_to_cover_two_rook_targets"
        analysis = self.assertFeature(board, "d5e7", feature, {chess.B4: None})
        witness, = [e for e in analysis.matches if e.rule == feature]
        self.assertEqual(dict(witness.bindings)["via"], chess.C6)
        for move in ("Ne7", "Ke3", "Nc6"):
            board.push_san(move)
        for pawn in (chess.A5, chess.B4):
            self.assertIn(chess.C6, board.attackers(chess.BLACK, pawn))
