"""Active kings and pawn targets in queenless positions with rooks."""

import chess

from .core import Explanation
from .endgame import distance_to_center
from .queries import moves_by, passed_pawns
from .registry import rule


def queenless_rooks(context):
    return context.board.rooks and not context.board.queens


@rule(when=queenless_rooks)
def king_attacks_bishop(context):
    board = context.board
    us = board.turn
    bishops = board.pieces_mask(chess.BISHOP, not us)
    for move in context.query(moves_by(chess.KING, capture=False)):
        target = chess.BB_KING_ATTACKS[move.to_square] & bishops & ~chess.BB_KING_ATTACKS[move.from_square]
        if target:
            yield Explanation(move, "king_approaches_bishop_with_rooks_in_play",
                              ("The king approaches with tempo on the opposing bishop.",),
                              bindings=(("bishop", chess.lsb(target)),))


@rule(when=queenless_rooks)
def king_moves_towards_passer(context):
    board = context.board
    us = board.turn
    king = board.king(us)
    own = chess.BB_KING_ATTACKS[king] & board.pieces_mask(chess.PAWN, us)
    if not own:
        return
    for move in context.query(moves_by(chess.KING, capture=False)):
        end = move.to_square
        adjacent = chess.BB_KING_ATTACKS[end] & chess.BB_RANKS[chess.square_rank(end)] & own
        retreat = (chess.square_rank(king) - chess.square_rank(end)) * (1 if us else -1)
        if not adjacent or retreat <= 0 or distance_to_center(end) >= distance_to_center(king):
            continue
        for pawn in passed_pawns(board, not us):
            if chess.square_distance(end, pawn) < chess.square_distance(king, pawn):
                yield Explanation(move, "king_nears_passer_staying_beside_own_pawn",
                                  ("The king retreats toward the passed pawn and the center while still covering its own pawn.",),
                                  bindings=(("passer", pawn), ("defended", chess.lsb(adjacent))))


@rule(when=queenless_rooks)
def king_takes_loose_pawn(context):
    for move in context.query(moves_by(chess.KING, target=chess.PAWN)):
        yield Explanation(move, "king_takes_pawn_in_queenless_rook_ending",
                          ("The king can safely take a pawn with the queens gone.",), lines=((move,),))


@rule(when=queenless_rooks)
def king_helps_convert_against_pawns(context):
    board = context.board
    us = board.turn
    if board.occupied_co[not us] & ~(board.kings | board.pawns):
        return
    for move in context.query(moves_by(chess.KING, capture=False)):
        progress = distance_to_center(move.from_square) - distance_to_center(move.to_square)
        if progress > 0:
            for pawn in passed_pawns(board, not us):
                if chess.square_distance(move.to_square, pawn) < chess.square_distance(move.from_square, pawn):
                    yield Explanation(move, "king_joins_rook_against_lone_pawns",
                                      ("Only pawns remain beside the opposing king. The king centralizes toward a passer.",),
                                      bindings=(("pawn", pawn),), lines=((move,),))


@rule(when=queenless_rooks)
def checking_rook_targets_pawn(context):
    board = context.board
    us = board.turn
    king = board.king(not us)
    for move in context.query(moves_by(chess.ROOK, capture=False, check=True)):
        end = move.to_square
        if chess.square_file(end) != chess.square_file(king) or context.captures_on_landing(move):
            continue
        attacked = context.child(move).attacks_mask(end) & board.pieces_mask(chess.PAWN, not us)
        for pawn in chess.scan_forward(attacked):
            if chess.between(king, pawn) & chess.BB_SQUARES[end]:
                yield Explanation(move, "rook_checks_between_king_and_pawn_on_file",
                                  ("The rook gives check on the file while attacking a pawn in the opposite direction.",),
                                  bindings=(("pawn", pawn),))
