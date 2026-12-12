"""King flights beside an advanced pawn and shelter recovery."""

import chess

from ..core import Explanation
from ..queries import in_check, moves_by
from ..registry import rule


@rule(when=in_check)
def king_evades_queen_fork(context):
    board = context.board
    us = board.turn
    if not board.checkers_mask() & board.queens:
        return
    for move in context.moves_by_piece.get(chess.KING, ()):
        if (chess.BB_SQUARES[move.to_square] & (chess.BB_RANK_2 if us else chess.BB_RANK_7)
                and board.attackers_mask(us, move.to_square) & board.queens
                and context.child(move).attacks_mask(move.to_square) & board.pieces_mask(chess.BISHOP, us)
                & ~chess.BB_BACKRANKS):
            yield Explanation(move, "king_evades_queen_beside_bishop",
                              ("The king steps out of a queen check onto a queen-guarded square beside a bishop.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.KING, capture=False, to_mask=chess.BB_G1 | chess.BB_G8))
def king_returns_to_shelter(context, moves):
    board = context.board
    us = board.turn
    destination, shelter = (chess.G1, chess.G2) if us else (chess.G8, chess.G7)
    if not board.pieces_mask(chess.PAWN, us) & chess.BB_SQUARES[shelter]:
        return
    for move in moves:
        if move.to_square == destination and chess.square_rank(move.from_square) == chess.square_rank(shelter):
            yield Explanation(move, "king_returns_behind_g_pawn",
                              ("The exposed king returns to the home rank behind its g-pawn.",),
                              lines=((move,),))
