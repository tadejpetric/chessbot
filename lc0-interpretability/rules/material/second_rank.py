"""Defending against rooks and knights that have reached the second rank."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


def invaders(context):
    board = context.board
    if board.queens or not board.pieces_mask(chess.ROOK, board.turn):
        return chess.BB_EMPTY
    second = chess.BB_RANK_2 if board.turn else chess.BB_RANK_7
    return second & board.occupied_co[not board.turn] & (board.rooks | board.knights)


@rule(when=invaders)
def corner_rook_attacks_invading_knight(context):
    board = context.board
    knights = context.query(invaders) & board.knights
    if not knights:
        return
    for move in context.query(moves_by(chess.ROOK, from_mask=chess.BB_CORNERS, capture=False)):
        if chess.square_distance(move.from_square, move.to_square) != 1:
            continue
        targets = context.child(move).attacks_mask(move.to_square) & knights
        if targets and not context.captures_on_landing(move):
            yield Explanation(move, "corner_rook_attacks_knight_on_second_rank",
                              ("The corner rook steps across to attack the invading knight.",),
                              bindings=(("knight", chess.lsb(targets)),))


@rule(when=invaders)
def offer_back_rank_exchange(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.ROOK, us) & chess.BB_BACKRANKS
    enemy = context.query(invaders) & board.rooks
    if chess.popcount(own) < 2 or not enemy:
        return
    # Prefer the invader closest to the king. Keep the distant rook behind
    # the exchange so it can recapture without leaving the back rank.
    king = board.king(us)
    nearest = min(chess.square_distance(king, rook) for rook in chess.scan_forward(enemy))
    for move in context.query(moves_by(chess.ROOK, from_mask=chess.BB_BACKRANKS, to_mask=chess.BB_BACKRANKS, capture=False)):
        end = move.to_square
        child = context.child(move)
        for reply in context.captures_on_landing(move):
            invader = reply.from_square
            if (not chess.BB_SQUARES[invader] & enemy or chess.square_distance(invader, end) != 1
                    or chess.square_distance(king, invader) != nearest):
                continue
            after = play(child, reply)
            for back in after.generate_legal_captures(from_mask=own, to_mask=chess.BB_SQUARES[end]):
                first = chess.square_distance(move.from_square, end)
                second = chess.square_distance(back.from_square, end)
                if first < second or (first == second and board.attacks_mask(back.from_square) & board.knights
                                      & context.query(invaders)):
                    yield Explanation(move, "near_rook_offers_exchange_against_second_rank_invader",
                                      ("A nearby rook challenges the invading rook closest to the king.",
                                       "The other rook can complete the trade."),
                                      lines=((move, reply, back),))


@rule(when=invaders)
def bishop_hits_invader(context):
    board = context.board
    rooks = context.query(invaders) & board.rooks
    if not rooks:
        return
    for move in context.query(moves_by(chess.BISHOP, capture=False)):
        attacked = context.child(move).attacks_mask(move.to_square) & rooks
        if attacked and not context.captures_on_landing(move):
            yield Explanation(move, "bishop_attacks_invading_rook_from_safe_square",
                              ("The bishop attacks an invading rook without allowing an immediate capture.",),
                              bindings=(("rook", chess.lsb(attacked)),))


@rule(when=invaders)
def trade_off_doubled_rooks(context):
    board = context.board
    if chess.popcount(context.query(invaders) & board.rooks) < 2:
        return
    for move in context.query(moves_by(chess.ROOK, target=chess.ROOK)):
        if not chess.BB_SQUARES[move.to_square] & context.query(invaders):
            continue
        for reply in context.captures_on_landing(move):
            if board.piece_type_at(reply.from_square) == chess.ROOK:
                yield Explanation(move, "rook_breaks_up_pair_on_second_rank",
                                  ("A rook exchange removes one of the two rooks on the second rank.",),
                                  lines=((move, reply),))


@rule(when=invaders)
def king_escapes_rook_check(context):
    board = context.board
    us = board.turn
    if not board.checkers_mask() & board.rooks:
        return
    forward = 1 if us else -1
    for move in context.query(moves_by(chess.KING, capture=False)):
        start, end = move.from_square, move.to_square
        beside = chess.BB_KING_ATTACKS[end] & chess.BB_RANKS[chess.square_rank(end)]
        if (chess.square_rank(end) - chess.square_rank(start) == forward
                and beside & board.pieces_mask(chess.PAWN, us)):
            yield Explanation(move, "king_escapes_invading_rooks_forward_beside_pawn",
                              ("The king steps forward out of rook check and stays beside a friendly pawn.",),
                              lines=((move,),))
