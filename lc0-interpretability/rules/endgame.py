"""King activity after the major pieces have been exchanged."""

import chess

from .core import Explanation


def distance_to_center(square):
    file = chess.square_file(square)
    rank = chess.square_rank(square)
    return min(abs(file - 3), abs(file - 4)) + min(abs(rank - 3), abs(rank - 4))


def king_approaches_center_in_minor_piece_endgame(context):
    board = context.board
    if board.queens or board.rooks or not board.pawns:
        return
    minors = board.knights | board.bishops
    if any((minors & board.occupied_co[color]).bit_count() > 1 for color in chess.COLORS):
        return
    king = board.king(board.turn)
    if king is None:
        return
    distance = distance_to_center(king)
    for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[king]):
        improvement = distance - distance_to_center(move.to_square)
        if improvement > 0:
            yield Explanation(
                move, "king_approaches_center_in_minor_piece_endgame",
                ("With the major pieces gone, the king can move closer to the center.",
                 "A step inward by both file and rank brings the king closer than a sideways step."),
                activation=float(improvement),
                bindings=(("king_start", king), ("king_landing", move.to_square)),
                lines=((move,),),
            )
