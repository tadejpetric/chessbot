"""Preparing a break against the c- and e-pawn bind in the Hedgehog."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


def bind(board, color):
    fourth = chess.BB_RANK_4 if color else chess.BB_RANK_5
    own = board.pieces_mask(chess.PAWN, color) & fourth
    opposing_third = chess.BB_RANK_6 if color else chess.BB_RANK_3
    enemy = board.pieces_mask(chess.PAWN, not color)
    return (own & chess.BB_FILE_C and own & chess.BB_FILE_E
            and enemy & opposing_third & chess.BB_FILE_D and enemy & opposing_third & chess.BB_FILE_E
            and not enemy & chess.BB_FILE_C)


def holding_bind(context):
    return bind(context.board, context.board.turn)


def facing_bind(context):
    return bind(context.board, not context.board.turn)


@rule(when=facing_bind)
def attack_the_bind(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    enemy = board.pieces_mask(chess.PAWN, not us)
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    if not own & third & chess.BB_FILE_B:
        return
    for move in context.query(moves_by(chess.QUEEN, from_mask=chess.BB_BACKRANKS & chess.BB_FILE_D,
                                       to_mask=second & chess.BB_FILE_C, capture=False)):
        target = context.child(move).attacks_mask(move.to_square) & enemy & chess.BB_FILE_C
        if target and not context.captures_on_landing(move):
            yield Explanation(move, "queen_takes_aim_at_bind_on_half_open_c_file",
                              ("The queen develops on the half-open file with an attack on the c-pawn.",),
                              bindings=(("pawn", chess.lsb(target)),))
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_A, to_mask=third, capture=False)):
        entry = chess.lsb(chess.BB_PAWN_ATTACKS[us][move.to_square])
        if (not board.piece_at(entry) and chess.BB_PAWN_ATTACKS[us][entry] & enemy & chess.BB_FILE_C
                and board.pieces_mask(chess.BISHOP, us) & second & chess.BB_FILE_B):
            yield Explanation(move, "a_pawn_prepares_b_pawn_break_against_bind",
                              ("The a-pawn prepares to support a b-pawn challenge to the c-pawn.",),
                              bindings=(("break", entry),), lines=((move,),))
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_B & third, capture=False)):
        end = move.to_square
        if not (board.pieces_mask(chess.ROOK, us) & chess.BB_FILE_C
                and chess.BB_PAWN_ATTACKS[us][end] & enemy & chess.BB_FILE_C):
            continue
        for take in context.captures_on_landing(move):
            if not chess.BB_SQUARES[take.from_square] & enemy & chess.BB_FILE_C:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=own & chess.BB_FILE_A, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "b_pawn_break_opens_rook_file_with_a_pawn_recapture",
                                  ("A b-pawn break draws the c-pawn off the rook's file."
                                   " The a-pawn can take back.",),
                                  lines=((move, take, back),))


@rule(when=facing_bind)
def clear_second_rank_for_rook(context):
    board = context.board
    us = board.turn
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    rook = board.pieces_mask(chess.ROOK, us) & second & chess.BB_FILE_A
    if not (rook and board.pieces_mask(chess.ROOK, us) & chess.BB_FILE_C):
        return
    for move in context.query(moves_by(chess.BISHOP, from_mask=second & chess.BB_FILE_B,
                                       to_mask=chess.BB_CORNERS & chess.BB_FILE_A, capture=False)):
        child = context.child(move)
        if (child.attacks_mask(chess.lsb(rook)) & second & chess.BB_FILE_C
                and child.attacks_mask(move.to_square) & board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_E):
            yield Explanation(move, "bishop_retreats_to_corner_to_clear_rook_route",
                              ("The bishop keeps the long diagonal and makes room to double on the c-file.",),
                              lines=((move,),))


@rule(when=holding_bind)
def consolidate_and_expand(context):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    fourth = chess.BB_RANK_4 if us else chess.BB_RANK_5
    own = board.pieces_mask(chess.PAWN, us)
    for move in context.query(moves_by(chess.PAWN, to_mask=third & chess.BB_FILE_B, capture=False)):
        target = chess.BB_PAWN_ATTACKS[us][move.to_square] & own & fourth & chess.BB_FILE_C
        if target and not board.attackers_mask(us, chess.lsb(target)) & own:
            yield Explanation(move, "b_pawn_shores_up_unprotected_c_pawn_in_bind",
                              ("The b-pawn provides the first pawn guard for the c-pawn in the bind.",),
                              bindings=(("pawn", chess.lsb(target)),))
    if not own & third & chess.BB_FILE_B:
        return
    for move in context.query(moves_by(chess.PAWN, to_mask=fourth & chess.BB_FILE_G, capture=False)):
        end = move.to_square
        advance = end + (8 if us else -8)
        if (own & fourth & chess.BB_FILE_F and board.attackers_mask(us, end) & board.queens
                and chess.BB_PAWN_ATTACKS[us][advance] & board.pieces_mask(chess.KNIGHT, not us)
                and not board.piece_at(advance)):
            yield Explanation(move, "queen_backs_g_pawn_preparing_knight_chase_behind_bind",
                              ("With the c-pawn reinforced, the queen backs a g-pawn advance beside the f-pawn."
                               " The next step could chase a knight.",), lines=((move,),))
    for move in context.query(moves_by(chess.ROOK, from_mask=chess.BB_CORNERS,
                                       to_mask=chess.BB_FILE_C, capture=False)):
        if (board.pieces_mask(chess.ROOK, not us) & chess.BB_FILE_C
                and board.pieces_mask(chess.KNIGHT, us) & third & chess.BB_FILE_C):
            yield Explanation(move, "rook_lines_up_behind_knight_and_c_pawn_against_opposing_rook",
                              ("The rook joins the knight and pawn on the file occupied by the enemy rook.",),
                              lines=((move,),))


@rule(when=facing_bind)
def prevent_or_answer_kingside_break(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    enemy = board.pieces_mask(chess.PAWN, not us)
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_E, capture=False)):
        if (board.attackers_mask(not us, move.from_square) & enemy
                and chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.KNIGHT, not us)
                and board.attackers_mask(us, move.to_square) & own):
            yield Explanation(move, "e_pawn_evades_f_pawn_by_chasing_central_knight",
                              ("The e-pawn escapes the f-pawn's attack and drives at the central knight.",),
                              lines=((move,),))
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_H, to_mask=third, capture=False)):
        end = move.to_square
        for square in chess.scan_forward(chess.BB_PAWN_ATTACKS[us][end]):
            start = square + (8 if us else -8)
            if (chess.BB_SQUARES[start] & enemy and not board.piece_at(square)
                    and chess.BB_PAWN_ATTACKS[not us][square] & board.pieces_mask(chess.KNIGHT, us)):
                yield Explanation(move, "h_pawn_covers_advance_that_would_chase_king_knight",
                                  ("The h-pawn covers the g-pawn's next square before it can attack the knight.",),
                                  lines=((move,),))
