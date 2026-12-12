"""Drawing a blockading rook away and promoting under knight protection."""

import chess

from .core import Explanation
from .geometry import play
from .queries import moves_by
from .registry import rule


def promotion_exchanges(board):
    """Offer the new queen for a rook when a knight can finish the exchange."""
    for move in board.generate_legal_moves(from_mask=board.pawns, to_mask=chess.BB_BACKRANKS):
        if move.promotion != chess.QUEEN:
            continue
        target = chess.BB_SQUARES[move.to_square]
        if not board.attackers_mask(board.turn, move.to_square) & board.knights:
            continue
        promoted = play(board, move)
        for reply in promoted.generate_legal_captures(from_mask=promoted.rooks, to_mask=target):
            after = play(promoted, reply)
            for take in after.generate_legal_captures(from_mask=after.knights, to_mask=target):
                if not any(play(after, take).generate_legal_captures(to_mask=target)):
                    yield move, reply, take


@rule(moves=moves_by(chess.PAWN, to_mask=chess.BB_BACKRANKS))
def queen_promotion_under_knight_cover(context, moves):
    for line in promotion_exchanges(context.board):
        yield Explanation(line[0], "queen_promotion_with_knight_recapture_against_rook",
                          ("If the rook takes the new queen, a knight can take that rook without a recapture.",),
                          lines=(line,))


@rule(moves=moves_by(chess.ROOK, target=chess.ROOK, to_mask=chess.BB_BACKRANKS))
def draw_rook_off_promotion_square(context, moves):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    if not board.pieces_mask(chess.PAWN, us) & seventh or not board.pieces_mask(chess.KNIGHT, us):
        return
    for move in moves:
        for reply in context.captures_on_landing(move):
            if board.piece_type_at(reply.from_square) != chess.ROOK:
                continue
            after = play(context.child(move), reply)
            for promotion, capture, take in promotion_exchanges(after):
                if (promotion.to_square == reply.from_square and capture.from_square == move.to_square
                        and not after.is_capture(promotion)):
                    yield Explanation(move, "rook_trade_draws_blockader_off_knight_backed_promotion",
                                      ("A rook recapture vacates the promotion square.",
                                       "If that rook then takes the queen, the knight takes the rook."),
                                      lines=((move, reply, promotion, capture, take),))


@rule(moves=moves_by(chess.KNIGHT, target=chess.ROOK, to_mask=chess.BB_BACKRANKS))
def knight_takes_last_rook(context, moves):
    board = context.board
    us = board.turn
    if board.queens or chess.popcount(board.pieces_mask(chess.ROOK, not us)) != 1:
        return
    for move in moves:
        if context.captures_on_landing(move):
            continue
        for other in board.generate_legal_captures(from_mask=board.rooks, to_mask=chess.BB_SQUARES[move.to_square]):
            if not chess.BB_SQUARES[other.from_square] & chess.BB_BACKRANKS:
                yield Explanation(move, "knight_takes_last_rook_preserving_active_rook",
                                  ("Both pieces can take the last opposing rook. The knight capture leaves the rook active.",),
                                  lines=((move,), (other,)))
