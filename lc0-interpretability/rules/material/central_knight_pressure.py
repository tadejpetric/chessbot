"""Attacks and counterattacks on a knight in the center."""

import chess

from ..core import Explanation
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def chased_knight_hits_minor(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        if not board.attackers_mask(not us, start) & board.pawns:
            continue
        targets = chess.BB_KNIGHT_ATTACKS[end] & board.occupied_co[not us]
        if (targets & board.knights and chess.BB_SQUARES[end] & CENTER
                and not board.attackers_mask(not us, end) & board.pawns):
            yield Explanation(move, "chased_knight_centralizes_against_knight",
                              ("A knight escapes a pawn by challenging another knight from the center.",),
                              bindings=(("knight", chess.lsb(targets & board.knights)),))
        if (targets & board.bishops and chess.BB_SQUARES[start] & CENTER
                and board.attackers_mask(us, end) & board.pawns):
            yield Explanation(move, "chased_center_knight_hits_bishop_under_pawn_cover",
                              ("The knight leaves the center under pawn attack and attacks a bishop from a pawn-supported post.",),
                              bindings=(("bishop", chess.lsb(targets & board.bishops)),))


@rule(moves=moves_by(chess.KNIGHT, target=chess.BISHOP, to_mask=CENTER))
def knight_exchanges_central_bishop(context, moves):
    for move in moves:
        child = context.child(move)
        for reply in context.captures_on_landing(move):
            if child.piece_type_at(reply.from_square) == chess.KNIGHT:
                yield Explanation(move, "knight_takes_central_bishop_before_knight_recapture",
                                  ("A knight trades for a central bishop that another knight can recapture.",),
                                  lines=((move, reply),))


@rule(moves=moves_by(chess.QUEEN, to_mask=CENTER, capture=False))
def queen_pressures_center_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        targets = context.child(move).attacks_mask(move.to_square) & board.pieces_mask(chess.KNIGHT, not us) & CENTER
        for knight in chess.scan_forward(targets):
            if not board.is_attacked_by(not us, knight) and not context.captures_on_landing(move):
                yield Explanation(move, "queen_centralizes_attacking_loose_knight",
                                  ("The queen takes a central post and attacks an undefended central knight.",),
                                  bindings=(("knight", knight),))


@rule(moves=moves_by(chess.PAWN, capture=False))
def pawn_secures_or_chases_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        for knight in chess.scan_forward(chess.BB_PAWN_ATTACKS[us][end] & board.knights & CENTER):
            if (board.color_at(knight) == us and not board.is_attacked_by(us, knight)
                    and board.attackers_mask(not us, knight) & board.queens):
                yield Explanation(move, "pawn_defends_loose_knight_from_queen",
                                  ("A pawn gives a loose central knight its first defender against the queen.",),
                                  bindings=(("knight", knight),))
            if (board.color_at(knight) != us and board.attackers_mask(us, knight) & board.queens
                    and board.attackers_mask(us, end) & board.pawns):
                yield Explanation(move, "supported_pawn_joins_queen_against_knight",
                                  ("A pawn-supported advance adds to the queen's attack on a central knight.",),
                                  bindings=(("knight", knight),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_FILE_A | chess.BB_FILE_H, capture=False))
def knight_from_rim_invites_exchange(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(us, end) & board.pawns & CENTER:
            continue
        child = context.child(move)
        for reply in context.captures_on_landing(move):
            if child.piece_type_at(reply.from_square) == chess.BISHOP:
                yield Explanation(move, "rim_knight_offers_bishop_trade_under_center_pawn",
                                  ("A rim knight invites a bishop exchange on a square guarded by a central pawn.",),
                                  lines=((move, reply),))


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT))
def bishop_takes_advanced_knight(context, moves):
    board = context.board
    us = board.turn
    fourth = chess.BB_RANK_4 if us else chess.BB_RANK_5
    for move in moves:
        if (chess.BB_SQUARES[move.to_square] & fourth
                and board.attackers_mask(not us, move.to_square) & board.pawns & CENTER):
            yield Explanation(move, "bishop_takes_pawn_supported_advanced_knight",
                              ("The bishop removes an advanced knight anchored by a central pawn.",),
                              lines=((move,),))
