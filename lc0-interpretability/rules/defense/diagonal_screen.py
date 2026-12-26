"""When a rook can take beside the king, check who covers its landing square."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by
from ..registry import rule


def rook_threats(board):
    us = board.turn
    king = board.king(us)
    if king is None:
        return
    shelter = chess.BB_KING_ATTACKS[king] & board.pieces_mask(chess.PAWN, us)
    for pawn in chess.scan_forward(shelter):
        for rook in chess.scan_forward(board.attackers_mask(not us, pawn) & board.rooks):
            yield rook, pawn


def uncovered_support(board, exposed, pawn, knight):
    """The departing knight must have been the last screen on the diagonal."""
    sliders = exposed.attackers_mask(exposed.turn, pawn) & (exposed.bishops | exposed.queens)
    for slider in chess.scan_forward(sliders & chess.BB_DIAG_ATTACKS[pawn][0]):
        if chess.between(slider, pawn) & board.occupied == chess.BB_SQUARES[knight]:
            yield slider


@rule(moves=moves_by(chess.KNIGHT, check=True))
def choose_checking_knight(context, moves):
    if len(moves) < 2:
        return
    board = context.board
    us = board.turn
    for rook, pawn in rook_threats(board):
        # The opponent will be in check. Assess the geometry of a later
        # rook sacrifice, including x-rays through the vacated squares.
        vacated = chess.BB_SQUARES[rook] | board.pieces_mask(chess.KING, us)
        for move in moves:
            child = context.child(move)
            if not child.attackers_mask(not us, pawn) & chess.BB_SQUARES[rook]:
                continue
            if child.attackers_mask(not us, pawn, child.occupied & ~vacated) & ~vacated:
                continue
            for other in moves:
                if move == other or move.to_square != other.to_square:
                    continue
                for slider in uncovered_support(board, context.child(other), pawn, other.from_square):
                    yield Explanation(move, "knight_check_preserves_diagonal_screen",
                                      ("Both knights can give the same check. Moving the screening knight"
                                       " would give the rook diagonal support for a capture beside the king.",),
                                      lines=((move,), (other,)),
                                      bindings=(("screen", other.from_square), ("slider", slider),
                                                ("rook", rook), ("pawn", pawn)))


@rule(moves=moves_by(chess.PAWN, capture=False))
def interpose_against_rook_sacrifice(context, moves):
    board = context.board
    us = board.turn
    for rook, pawn in rook_threats(board):
        bishops = board.attackers_mask(not us, pawn) & board.bishops
        for move in moves:
            end = move.to_square
            targets = chess.BB_PAWN_ATTACKS[us][end]
            if not (targets & bishops and targets & chess.BB_SQUARES[rook]):
                continue
            child = context.child(move)
            take = chess.Move(rook, pawn)
            back = chess.Move(board.king(us), pawn)
            if (not child.attackers_mask(not us, pawn) & bishops and child.is_legal(take)
                    and play(child, take).is_legal(back) and not exchange_on(child, end)[0]):
                yield Explanation(move, "pawn_fork_screens_shelter_from_bishop",
                                  ("The pawn forks the rook and its supporting bishop."
                                   " It blocks the diagonal so the king can take the invading rook.",),
                                  lines=((move, take, back),))
