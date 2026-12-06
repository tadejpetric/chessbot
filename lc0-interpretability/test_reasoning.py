"""Regression tests for the chess mechanics, independent of weights and inference."""

import unittest

import chess

from position import case_board
from reasoning import (
    captures_against_pinned_defenders,
    choose_move,
    immediate_mates,
    line_san,
    only_safe_evasion,
    quiet_mate_threats,
    rook_bishop_mates,
    royal_knight_forks,
    sacrifices_for_mate,
)
from suite_cases import load_boards


def relocate(board, origin, destination):
    edited = board.copy(stack=False)
    piece = edited.remove_piece_at(chess.parse_square(origin))
    edited.set_piece_at(chess.parse_square(destination), piece)
    if not edited.is_valid():
        raise AssertionError(f"Invalid test board: {edited.fen()}")
    return edited


def sequence(board, *moves):
    position = board.copy(stack=False)
    for move in moves:
        position.push_san(move)
    return position


class MechanicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.boards, _ = load_boards()

    def test_double_check_covers_both_king_replies(self):
        # Covers: reasoning.rook_bishop_mates
        # Source: master-13302, ply 38 (Morphy–Morphy).
        # Both mating branches matter because defending kings can choose either escape.
        board = case_board()
        proof, = rook_bishop_mates(board)
        self.assertEqual(proof.move, chess.Move.from_uci("e7f7"))
        self.assertEqual(proof.bishop, chess.A3)
        self.assertEqual(proof.queen, chess.D5)
        self.assertEqual(
            {line_san(board, (proof.move, branch.reply, branch.mate)) for branch in proof.branches},
            {"Rxf7+ Kg8 Rf8#", "Rxf7+ Ke8 Qd7#"},
        )

    def test_double_check_requires_support_for_sacrificial_rook(self):
        # Covers: reasoning.rook_bishop_mates
        # Source: master-13302, ply 38, with an e6 blocker.
        # A double check still fails if the king can take the checking rook.
        board = case_board().copy(stack=False)
        board.set_piece_at(chess.E6, chess.Piece(chess.PAWN, chess.BLACK))
        self.assertIn(chess.Move.from_uci("f8f7"), sequence(board, "Rxf7+").legal_moves)
        self.assertFalse(list(rook_bishop_mates(board)))

    def test_back_rank_mate_checks_flight_squares(self):
        # Covers: reasoning.immediate_mates
        # Source: master-02577, ply 72 (Carlsen–Svidler), with bishop relocations.
        # The e4 bishop guards the king's escape after the queen uncovers its diagonal.
        board = self.boards["back_rank"]
        proof, = immediate_mates(board)
        self.assertEqual((board.san(proof.move), proof.rule), ("Qc8#", "back_rank_mate"))
        self.assertEqual(relocate(board, "e4", "d3").san(proof.move), "Qc8#")
        opened = relocate(board, "e4", "f3")
        checked = sequence(opened, "Qc8+")
        self.assertEqual([checked.san(move) for move in checked.legal_moves], ["Kh7"])
        self.assertFalse(list(immediate_mates(opened)))

    def test_knight_fork_forces_a_safe_queen_capture_after_every_reply(self):
        # Covers: reasoning.royal_knight_forks
        # Source: master-11509, ply 38 (Kasparov–Andersson), with queen and bishop relocations.
        # A fork is a clean queen win only when every check evasion leaves the take safe.
        board = self.boards["royal_fork"]
        proof, = royal_knight_forks(board)
        self.assertEqual(
            {line_san(board, line) for line in proof.lines},
            {"Nd6+ Kf8 Nxb7", "Nd6+ Ke7 Nxb7", "Nd6+ Kd7 Nxb7"},
        )
        self.assertFalse(list(royal_knight_forks(relocate(board, "b7", "c7"))))
        defended = relocate(board, "d8", "e7")
        self.assertIn(chess.Move.from_uci("e7d6"), sequence(defended, "Nd6+").legal_moves)
        self.assertFalse(list(royal_knight_forks(defended)))

    def test_fork_does_not_claim_a_queen_win_that_trades_the_knight(self):
        # Covers: reasoning.royal_knight_forks
        # Source: master-11509, ply 38, with an added defending knight on a5.
        # A defending knight on a5 can recapture on b7, which invalidates the clean prize.
        board = self.boards["royal_fork"].copy(stack=False)
        board.set_piece_at(chess.A5, chess.Piece(chess.KNIGHT, chess.BLACK))
        after_take = sequence(board, "Nd6+", "Kf8", "Nxb7")
        self.assertIn(chess.Move.from_uci("a5b7"), after_take.legal_moves)
        self.assertFalse(list(royal_knight_forks(board)))

    def test_absolute_pin_distinguishes_geometry_from_legal_recapture(self):
        # Covers: reasoning.captures_against_pinned_defenders
        # Source: master-08502, ply 38 (Fischer–Mecking), with a king relocation.
        # An apparent defender cannot recapture off its pin ray if that exposes its king.
        board = self.boards["absolute_pin"]
        proof, = captures_against_pinned_defenders(board)
        self.assertEqual(board.san(proof.move), "Rxf6")
        child = sequence(board, "Rxf6")
        recapture = chess.Move.from_uci("g7f6")
        self.assertIn(recapture, child.pseudo_legal_moves)
        self.assertNotIn(recapture, child.legal_moves)
        self.assertIn(chess.Move.from_uci("g7g3"), child.legal_moves)
        unpinned = relocate(board, "g8", "h8")
        self.assertIn(recapture, sequence(unpinned, "Rxf6").legal_moves)
        self.assertFalse(list(captures_against_pinned_defenders(unpinned)))

    def test_defender_must_interpose_when_king_escape_allows_mate(self):
        # Covers: reasoning.only_safe_evasion
        # Source: master-02922, ply 53 (Nakamura–Carlsen), with a bishop relocation.
        # A legal evasion can still lose immediately, so check the opponent's next move.
        board = self.boards["only_evasion"]
        proof, = only_safe_evasion(board)
        self.assertEqual(board.san(proof.move), "Ng6")
        self.assertEqual([line_san(board, line) for line in proof.lines], ["Kh8 Qg7#"])
        weakened = relocate(board, "h6", "f4")
        self.assertIn(chess.Move.from_uci("h8g7"), sequence(weakened, "Kh8", "Qg7+").legal_moves)
        self.assertFalse(list(only_safe_evasion(weakened)))

    def test_quiet_mate_threat_is_verified_against_all_defenses(self):
        # Covers: reasoning.quiet_mate_threats
        # Source: master-10687, ply 84 (Hou–Zhang), with guard and file edits.
        # A quiet threat is a forced mate only if every actual defense allows a finish.
        board = self.boards["quiet_threat"]
        proof, = quiet_mate_threats(board)
        self.assertEqual(board.san(proof.move), "Qg4")
        child = sequence(board, "Qg4")
        self.assertFalse(child.is_check())
        self.assertEqual({line[1] for line in proof.lines}, set(child.legal_moves))
        self.assertEqual(len(proof.lines), 20)
        self.assertTrue(all(line[-1] == chess.Move.from_uci("g4g7") for line in proof.lines))
        self.assertFalse(list(quiet_mate_threats(relocate(board, "f6", "f5"))))
        self.assertFalse(list(quiet_mate_threats(relocate(board, "d7", "g8"))))

    def test_sacrifice_requires_a_working_follow_up_through_the_file(self):
        # Covers: reasoning.sacrifices_for_mate
        # Source: master-00274, ply 75 (Carlsen–Agdestein), with rear-rook and file edits.
        # Accepting the first rook only loses if the second rook can reach the mating square.
        board = self.boards["rook_sacrifice"]
        proof, = sacrifices_for_mate(board)
        self.assertEqual([line_san(board, line) for line in proof.lines], ["Rc1+ Bxc1 Rxc1#"])
        self.assertFalse(list(sacrifices_for_mate(relocate(board, "c7", "d7"))))
        self.assertFalse(list(sacrifices_for_mate(relocate(board, "d5", "c5"))))

    def test_color_reflection_and_history_preservation(self):
        # Rules depend on legal geometry for either side and must leave the caller's history intact.
        for label, board in {"original_morphy": case_board(), **self.boards}.items():
            with self.subTest(case=label):
                before = board.fen(), tuple(board.move_stack)
                move = choose_move(board)
                reflected = None
                if move is not None:
                    reflected = chess.Move(
                        chess.square_mirror(move.from_square), chess.square_mirror(move.to_square), move.promotion,
                    )
                self.assertEqual(choose_move(board.mirror()), reflected)
                self.assertEqual((board.fen(), tuple(board.move_stack)), before)

    def test_abstains_when_no_tactical_proof_fires(self):
        # A caller needs an explicit abstention when this small rule set has no basis for a move.
        self.assertIsNone(choose_move(chess.Board()))

    def test_equal_mating_proofs_do_not_trigger_arbitrary_move_selection(self):
        # Covers: reasoning.explain_move
        # Source: Synthetic FEN in this test with multiple mates in one.
        # Multiple equally short mates should leave move choice open without a tie-breaking rule.
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        self.assertGreater(len(list(immediate_mates(board))), 1)
        self.assertIsNone(choose_move(board))


if __name__ == "__main__":
    unittest.main()
