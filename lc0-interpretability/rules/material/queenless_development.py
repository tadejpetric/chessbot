"""Attacking an uncastled king after an early queen exchange."""

import chess

from ..core import Explanation
from ..queries import CENTER, moves_by
from ..registry import rule


def queenless_development(context):
    board = context.board
    return not board.queens and board.has_castling_rights(chess.WHITE) != board.has_castling_rights(chess.BLACK)


@rule(when=queenless_development)
def develop_against_uncastled_king(context):
    board = context.board
    us = board.turn
    if not board.has_castling_rights(not us):
        return
    king = board.king(not us)
    for move in context.query(moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False)):
        end = move.to_square
        targets = context.child(move).attacks_mask(end) & board.occupied_co[not us]
        if context.captures_on_landing(move):
            continue
        for knight in chess.scan_forward(targets & board.knights):
            if board.attacks_mask(knight) & board.pieces_mask(chess.PAWN, us) & CENTER:
                yield Explanation(move, "developing_bishop_attacks_knight_threatening_center_after_queen_trade",
                                  ("The bishop challenges the knight attacking a central pawn after the queens come off.",),
                                  bindings=(("knight", knight),))
        weak = targets & board.pawns & chess.BB_KING_ATTACKS[king]
        if weak:
            for square in chess.scan_forward(context.child(move).attacks_mask(end) & CENTER):
                if board.attackers_mask(us, square) & board.knights:
                    yield Explanation(move, "bishop_targets_shelter_covering_knight_entry",
                                      ("The bishop targets a pawn beside the uncastled king and covers a central knight entry.",),
                                      bindings=(("pawn", chess.lsb(weak)), ("entry", square)))


@rule(when=queenless_development)
def develop_guard_of_attacked_knight(context):
    board = context.board
    us = board.turn
    if not board.has_kingside_castling_rights(us):
        return
    for move in context.query(moves_by(chess.BISHOP, from_mask=chess.BB_FILE_F & chess.BB_BACKRANKS,
                                       to_mask=chess.BB_FILE_E, capture=False)):
        guarded = context.child(move).attacks_mask(move.to_square) & board.pieces_mask(chess.KNIGHT, us)
        for knight in chess.scan_forward(guarded):
            if board.attackers_mask(not us, knight) & board.bishops:
                yield Explanation(move, "king_bishop_covers_challenged_knight_after_queen_trade",
                                  ("The bishop develops in front of the king to cover a knight under bishop attack.",),
                                  bindings=(("knight", knight),))


@rule(moves=moves_by(chess.KNIGHT, check=True, capture=False))
def knight_checks_attacking_bishop_and_pawns(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        targets = chess.BB_KNIGHT_ATTACKS[move.to_square] & board.occupied_co[not us]
        if (targets & board.bishops & chess.BB_BACKRANKS and chess.popcount(targets & board.pawns) >= 2
                and not context.captures_on_landing(move)):
            yield Explanation(move, "knight_checks_hitting_home_bishop_and_two_pawns",
                              ("The knight checks while attacking a bishop on its home rank and two pawns.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.KING, to_mask=chess.BB_BACKRANKS, capture=False))
def king_covers_pawn_attacked_by_checking_knight(context, moves):
    board = context.board
    us = board.turn
    if board.queens or not board.is_check():
        return
    for knight in chess.scan_forward(board.checkers_mask() & board.knights):
        attacked = chess.BB_KNIGHT_ATTACKS[knight] & board.pieces_mask(chess.PAWN, us)
        for move in moves:
            defended = attacked & chess.BB_KING_ATTACKS[move.to_square]
            if defended:
                yield Explanation(move, "king_evades_knight_on_back_rank_guarding_forked_pawn",
                                  ("The king stays on the back rank to cover a pawn attacked by the checking knight.",),
                                  bindings=(("pawn", chess.lsb(defended)),))


@rule(moves=moves_by(chess.ROOK, from_mask=chess.BB_CORNERS, capture=False))
def rook_piles_up_on_home_bishop(context, moves):
    board = context.board
    us = board.turn
    if board.queens:
        return
    bishops = board.pieces_mask(chess.BISHOP, not us) & chess.BB_BACKRANKS
    for move in moves:
        for bishop in chess.scan_forward(context.child(move).attacks_mask(move.to_square) & bishops):
            knights = board.attackers_mask(us, bishop) & board.knights
            if knights and not context.captures_on_landing(move):
                yield Explanation(move, "corner_rook_joins_knight_against_home_bishop",
                                  ("The rook joins the knight in attacking an undeveloped bishop.",),
                                  bindings=(("bishop", bishop), ("knight", chess.lsb(knights))))


@rule(moves=moves_by(chess.KNIGHT, target=chess.PAWN))
def knight_takes_pawn_with_bishop_tempo(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        bishops = chess.BB_KNIGHT_ATTACKS[move.to_square] & board.pieces_mask(chess.BISHOP, not us)
        if bishops & chess.BB_BACKRANKS and not context.captures_on_landing(move):
            yield Explanation(move, "knight_takes_loose_pawn_with_tempo_on_back_rank_bishop",
                              ("The knight takes a pawn and attacks a bishop on its home rank.",),
                              bindings=(("bishop", chess.lsb(bishops & chess.BB_BACKRANKS)),))
