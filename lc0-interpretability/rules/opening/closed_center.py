"""Development behind opposed king pawns and pressure on the wings."""

import chess

from ..core import Explanation
from ..queries import CENTER, moves_by
from ..registry import rule


def locked_king_pawns(context):
    board = context.board
    return (board.pieces_mask(chess.PAWN, chess.WHITE) & chess.BB_E4
            and board.pieces_mask(chess.PAWN, chess.BLACK) & chess.BB_E5)


@rule(when=locked_king_pawns)
def prepare_kingside_fianchetto(context):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    if not board.pieces_mask(chess.PAWN, us) & third & chess.BB_FILE_D:
        return
    for move in context.query(moves_by(chess.PAWN, to_mask=third & chess.BB_FILE_G, capture=False)):
        if (board.attackers_mask(us, move.from_square) & board.bishops
                and not board.pieces_mask(chess.BISHOP, us) & ~chess.BB_BACKRANKS):
            yield Explanation(move, "prepare_fianchetto_behind_locked_king_pawns",
                              ("With the d-pawn supporting the locked e-pawn, the g-pawn opens a bishop diagonal.",),
                              lines=((move,),))


@rule(when=locked_king_pawns)
def attack_advanced_bishop(context):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    for move in context.query(moves_by(chess.PAWN, capture=False, to_mask=third & chess.BB_FILE_H)):
        targets = chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.BISHOP, not us)
        for bishop in chess.scan_forward(targets):
            if board.attacks_mask(bishop) & board.pieces_mask(chess.KNIGHT, us):
                yield Explanation(move, "edge_pawn_chases_bishop_attacking_knight",
                                  ("With the e-pawns locked, the edge pawn challenges a bishop attacking a knight.",),
                                  bindings=(("bishop", bishop),))


@rule(when=locked_king_pawns)
def attacked_bishop_exchanges_for_knight(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.BISHOP, target=chess.KNIGHT)):
        if board.attackers_mask(not us, move.from_square) & board.pawns:
            yield Explanation(move, "chased_bishop_trades_for_knight_in_closed_center",
                              ("The bishop evades a pawn by trading for a knight beside the locked center.",),
                              lines=((move,),))


@rule(when=locked_king_pawns)
def recaptures_beside_locked_center(context):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    for move in context.query(moves_by(chess.QUEEN, target=chess.BISHOP, to_mask=third)):
        if board.attackers_mask(us, move.to_square) & board.bishops and not context.captures_on_landing(move):
            yield Explanation(move, "queen_takes_bishop_preserving_fianchetto",
                              ("The queen takes the bishop while leaving a defending bishop in place.",),
                              lines=((move,),))
    for move in context.query(moves_by(chess.KNIGHT, target=chess.BISHOP, to_mask=third)):
        if board.attackers_mask(us, move.to_square) & board.bishops and board.attackers_mask(us, move.to_square) & board.pawns:
            yield Explanation(move, "knight_takes_bishop_preserving_bishop",
                              ("The knight recovers the bishop while a defending bishop stays in place.",),
                              lines=((move,),))


@rule(when=locked_king_pawns)
def reinforce_locked_pawn(context):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    own = board.pieces_mask(chess.PAWN, us) & CENTER & chess.BB_FILE_E
    for move in context.query(moves_by(chess.KNIGHT, from_mask=home, capture=False, to_mask=second)):
        if (chess.BB_KNIGHT_ATTACKS[move.to_square] & own
                and not board.attackers_mask(us, chess.lsb(own)) & board.pawns):
            yield Explanation(move, "knight_develops_behind_locked_center",
                              ("A home knight develops to the second rank to defend the locked e-pawn.",),
                              lines=((move,),))
    # A pawn lever can dissolve the chain immediately. The quiet queen
    # development here presumes the locked pawn will still need support.
    if board.attackers_mask(not us, chess.lsb(own)) & board.pawns:
        return
    for move in context.query(moves_by(chess.QUEEN, from_mask=home, capture=False, to_mask=second)):
        if (context.child(move).attacks_mask(move.to_square) & own
                and not board.has_castling_rights(us) and board.knights):
            yield Explanation(move, "queen_defends_locked_center_from_second_rank",
                              ("The queen develops to the second rank to defend the locked e-pawn.",),
                              lines=((move,),))


@rule(when=locked_king_pawns)
def queenside_space(context):
    board = context.board
    us = board.turn
    fourth = chess.BB_RANK_4 if us else chess.BB_RANK_5
    for move in context.query(moves_by(chess.PAWN, to_mask=fourth, capture=False)):
        end = move.to_square
        targets = chess.BB_PAWN_ATTACKS[us][end]
        if (chess.BB_SQUARES[end] & chess.BB_FILE_B and targets & board.pieces_mask(chess.KNIGHT, not us)
                and board.attackers_mask(us, end) & board.pawns):
            if board.pieces_mask(chess.ROOK, us) & chess.BB_FILE_E:
                yield Explanation(move, "b_pawn_chases_knight_with_center_rook",
                                  ("A rook already occupies the e-file when the b-pawn attacks the knight.",),
                                  lines=((move,),))
            yield Explanation(move, "b_pawn_chases_knight_with_support",
                              ("The supported b-pawn attacks a knight beside the locked center.",),
                              lines=((move,),))
        if (chess.BB_SQUARES[end] & chess.BB_FILE_A and not targets & board.occupied
                and any(board.attackers_mask(not us, target) & board.pawns for target in chess.scan_forward(targets))):
            yield Explanation(move, "a_pawn_contests_queenside_expansion",
                              ("The a-pawn controls a potential b-pawn expansion square also covered by an enemy pawn.",),
                              lines=((move,),))


@rule(when=locked_king_pawns)
def attacked_knight_returns_inward(context):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    for move in context.query(moves_by(chess.KNIGHT, capture=False, to_mask=third & chess.BB_FILE_E)):
        if (board.attackers_mask(not us, move.from_square) & board.pawns
                and board.pieces_mask(chess.PAWN, us) & chess.BB_SQUARES[move.to_square + (8 if us else -8)]
                and not context.captures_on_landing(move)):
            yield Explanation(move, "chased_knight_retreats_behind_locked_pawn",
                              ("The knight escapes a pawn attack by stepping behind its own locked e-pawn.",),
                              lines=((move,),))


@rule(when=locked_king_pawns)
def challenge_advanced_b_pawn(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_A, capture=False)):
        if (abs(move.to_square - move.from_square) == 16
                and chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.PAWN, not us)):
            yield Explanation(move, "a_pawn_break_beside_locked_center",
                              ("With the king pawns locked, the a-pawn challenges an advanced b-pawn.",),
                              lines=((move,),))
