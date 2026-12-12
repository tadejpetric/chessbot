"""Proofs."""

import chess

from ..core import Explanation, Strength
from ..geometry import play
from ..queries import can_fork_queen
from ..registry import rule


# Tested-by: test_reasoning.MechanicsTests.test_knight_fork_forces_a_safe_queen_capture_after_every_reply
# Tested-by: test_reasoning.MechanicsTests.test_fork_does_not_claim_a_queen_win_that_trades_the_knight
@rule(when=can_fork_queen)
def royal_knight_forks(context):
    board = context.board
    attacker = board.turn
    knights = board.pieces(chess.KNIGHT, attacker)
    enemy_queens = board.pieces(chess.QUEEN, not attacker)
    for move in board.generate_legal_moves(from_mask=int(knights)):
        if move not in context.checking_moves:
            continue
        child = context.child(move)
        if move.to_square not in child.checkers():
            continue
        for queen in child.attacks(move.to_square) & enemy_queens & child.occupied_co[not attacker]:
            roles = (("knight", move.to_square), ("queen", queen))
            yield Explanation(move, "knight_checks_and_attacks_queen",
                              ("The checking knight attacks an enemy queen.",), bindings=roles)
            take = chess.Move(move.to_square, queen)
            lines = []
            for reply in child.legal_moves:
                # Exclude queen exchanges from a proof that claims a clean queen win.
                if child.piece_type_at(reply.to_square) == chess.QUEEN:
                    break
                position = play(child, reply)
                if take not in position.legal_moves or any(
                    play(position, take).generate_legal_captures(to_mask=chess.BB_SQUARES[queen])
                ):
                    break
                lines.append((move, reply, take))
            else:
                if lines:
                    yield Explanation(
                        move, "royal_knight_fork",
                        (f"The knight checks and attacks the queen on {chess.square_name(queen)}.",
                         "Every legal reply leaves the queen capturable by that knight without a recapture."),
                        tuple(lines), Strength.CLEAN_QUEEN_WIN,
                        roles,
                    )


# Tested-by: test_reasoning.MechanicsTests.test_absolute_pin_distinguishes_geometry_from_legal_recapture
@rule()
def captures_against_pinned_defenders(context):
    board = context.board
    for move in board.generate_legal_captures():
        if board.piece_type_at(move.to_square) not in (chess.KNIGHT, chess.BISHOP, chess.ROOK):
            continue
        if board.piece_type_at(move.from_square) not in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK):
            continue
        child = context.child(move)
        if child.is_check():
            continue
        target = chess.BB_SQUARES[move.to_square]
        defenders = [
            reply.from_square for reply in child.generate_pseudo_legal_captures(to_mask=target)
            if child.is_pinned(child.turn, reply.from_square)
        ]
        if defenders:
            roles = tuple(("pinned_defender", square) for square in sorted(set(defenders)))
            squares = ", ".join(chess.square_name(square) for _, square in roles)
            yield Explanation(move, "pinned_piece_attacks_capture_square",
                              (f"The apparent defenders on {squares} are pinned to their king.",),
                              bindings=roles)
            if any(child.generate_legal_captures(to_mask=target)):
                continue
            yield Explanation(
                move, "capture_against_pin",
                (f"The apparent defenders on {squares} are pinned to their king.",
                 "There is no legal recapture on the destination."),
                ((move,),), Strength.NO_IMMEDIATE_RECAPTURE,
                roles,
            )
