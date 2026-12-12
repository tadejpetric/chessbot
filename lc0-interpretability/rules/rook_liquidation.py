"""Choosing the timing of rook exchanges in pawn-heavy endings."""

import chess

from .core import Explanation
from .queries import moves_by
from .registry import rule


def rooks_and_pawns(context):
    board = context.board
    return board.rooks and not (board.queens | board.knights | board.bishops)


@rule(when=rooks_and_pawns)
def rook_contest(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.ROOK, us)
    enemy = board.pieces_mask(chess.ROOK, not us)
    for move in context.query(moves_by(chess.ROOK, capture=False, to_mask=chess.BB_BACKRANKS)):
        if (chess.square_distance(move.from_square, board.king(us)) == 1
                and context.child(move).attacks_mask(move.to_square) & enemy):
            yield Explanation(move, "king_rook_contests_file_in_rook_ending",
                              ("The rook beside the king challenges an opposing rook.",),
                              lines=((move,),))
    for move in context.query(moves_by(chess.ROOK, target=chess.ROOK, check=True)):
        if chess.popcount(enemy) == 1:
            yield Explanation(move, "checking_exchange_removes_last_enemy_rook",
                              ("The checking exchange removes the last opposing rook.",),
                              lines=((move,),))
        if (chess.popcount(own) == 2 and board.attackers_mask(us, move.from_square) & own
                and chess.square_distance(board.king(not us), move.to_square) > 1):
            yield Explanation(move, "connected_rooks_exchange_with_check",
                              ("One of two connected rooks takes an opposing rook with check.",),
                              lines=((move,),))
    for move in context.query(moves_by(chess.KING, capture=False)):
        if (chess.popcount(own) == 2 and chess.popcount(enemy) == 2
                and chess.BB_SQUARES[move.to_square] & chess.BB_BACKRANKS
                and chess.BB_KING_ATTACKS[move.to_square] & own & ~chess.BB_KING_ATTACKS[move.from_square]):
            yield Explanation(move, "king_joins_contested_rook_before_exchange",
                              ("The king steps beside a rook before any of the four rooks has been exchanged.",),
                              lines=((move,),))
