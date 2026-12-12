"""Pressure on an advanced central knight and the pawn supporting it."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule
from .advanced_e_pawn import advanced_e_pawn, facing_advanced_e_pawn


def our_advanced_e_pawn(context):
    return advanced_e_pawn(context.board, context.board.turn)


@rule(when=our_advanced_e_pawn)
def knight_faces_supported_intruder(context):
    board = context.board
    us = board.turn
    intruders = board.pieces_mask(chess.KNIGHT, not us) & CENTER
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    for move in context.query(moves_by(chess.KNIGHT, to_mask=second, capture=False)):
        start, end = move.from_square, move.to_square
        for knight in chess.scan_forward(chess.BB_KNIGHT_ATTACKS[start] & intruders):
            supporting = board.attackers_mask(not us, knight) & board.pawns & CENTER
            for pawn in chess.scan_forward(supporting):
                advance = pawn + (-8 if us else 8)
                if (not chess.BB_KNIGHT_ATTACKS[end] & chess.BB_SQUARES[advance]
                        or context.captures_on_landing(move)):
                    continue
                take = chess.Move(start, knight)
                back = chess.Move(pawn, knight)
                if board.is_legal(take) and context.child(take).is_legal(back):
                    yield Explanation(move, "knight_evades_supported_intruder_covering_pawn_advance",
                                      ("The opposing knight can be recaptured by its central pawn."
                                       " Retreating covers the pawn's next step.",),
                                      bindings=(("intruder", knight), ("pawn", pawn)),
                                      lines=((move,), (take, back)))


@rule(when=facing_advanced_e_pawn)
def use_intruding_knight(context):
    board = context.board
    us = board.turn
    enemy = context.query(facing_advanced_e_pawn)
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_F, capture=False)):
        end = move.to_square
        if not chess.BB_PAWN_ATTACKS[us][end] & enemy:
            continue
        take = chess.Move(chess.lsb(enemy), end)
        child = context.child(move)
        if not child.is_legal(take):
            continue
        after = play(child, take)
        for back in after.generate_legal_captures(from_mask=board.knights & CENTER, to_mask=chess.BB_SQUARES[end]):
            if board.attackers_mask(us, back.from_square) & board.pawns & CENTER:
                yield Explanation(move, "f_pawn_hits_advanced_e_pawn_with_central_knight_recapture",
                                  ("A pawn-backed knight in the center can recapture if the e-pawn takes.",),
                                  lines=((move, take, back),))
    for move in context.query(moves_by(chess.KNIGHT, from_mask=CENTER, capture=False)):
        start, end = move.from_square, move.to_square
        attackers = board.attackers_mask(not us, start) & board.pawns
        if attackers & chess.BB_KNIGHT_ATTACKS[end] and not context.captures_on_landing(move):
            yield Explanation(move, "central_knight_escapes_and_attacks_chasing_pawn",
                              ("The knight retreats from the center and attacks the pawn that chased it.",),
                              bindings=(("pawn", chess.lsb(attackers & chess.BB_KNIGHT_ATTACKS[end])),))


@rule(when=our_advanced_e_pawn)
def counter_advanced_d_pawn(context):
    board = context.board
    us = board.turn
    intruder = board.pieces_mask(chess.PAWN, not us) & (chess.BB_D4 if us else chess.BB_D5)
    if not intruder:
        return
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_C, capture=False)):
        end = move.to_square
        if not chess.BB_PAWN_ATTACKS[us][end] & intruder:
            continue
        take = chess.Move(chess.lsb(intruder), end)
        child = context.child(move)
        if not child.is_legal(take):
            continue
        after = play(child, take)
        for back in after.generate_legal_captures(from_mask=board.knights & chess.BB_FILE_E,
                                                 to_mask=chess.BB_SQUARES[end]):
            yield Explanation(move, "c_pawn_hits_intruder_with_e_file_knight_recapture",
                              ("The c-pawn challenges the advanced d-pawn."
                               " Exchanging lets the knight return toward the center.",),
                              lines=((move, take, back),))


@rule(when=facing_advanced_e_pawn)
def develop_behind_intruding_pawn(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us) & (chess.BB_D5 if us else chess.BB_D4)
    if not own:
        return
    for move in context.query(moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False)):
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end]
        if (targets & own and targets & context.query(facing_advanced_e_pawn)
                and board.pieces_mask(chess.KNIGHT, us) & chess.BB_FILES[chess.square_file(end)]
                and not context.captures_on_landing(move)):
            yield Explanation(move, "knight_develops_behind_partner_defending_intruder_and_attacking_e_pawn",
                              ("The knight develops behind the other knight, defending the d-pawn"
                               " and attacking the opposing e-pawn.",), lines=((move,),))


def knights_screening_queen(board, bishop, us):
    """Two friendly knights between an enemy bishop and the queen."""
    for queen in board.pieces(chess.QUEEN, us):
        if not chess.BB_DIAG_ATTACKS[bishop][0] & chess.BB_SQUARES[queen]:
            continue
        blockers = chess.between(bishop, queen) & board.occupied
        if blockers.bit_count() == 2 and not blockers & ~board.pieces_mask(chess.KNIGHT, us):
            yield queen, blockers


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False))
def line_up_against_knights(context, moves):
    board = context.board
    for move in moves:
        if context.captures_on_landing(move):
            continue
        for queen, knights in knights_screening_queen(context.child(move), move.to_square, not board.turn):
            yield Explanation(move, "bishop_develops_against_two_knights_screening_queen",
                              ("The bishop develops onto the diagonal shared by two enemy knights and their queen.",),
                              bindings=(("queen", queen), ("front", chess.lsb(knights & context.child(move).attacks_mask(move.to_square)))),
                              lines=((move,),))


@rule(when=our_advanced_e_pawn)
def move_rear_knight_to_release_bishop(context):
    board = context.board
    us = board.turn
    for bishop in board.pieces(chess.BISHOP, not us):
        for queen, knights in knights_screening_queen(board, bishop, us):
            rear = knights & board.attacks_mask(queen)
            for move in context.query(moves_by(chess.KNIGHT, to_mask=chess.BB_FILE_G, capture=False)):
                start, end = move.from_square, move.to_square
                if not (chess.BB_SQUARES[start] & rear and board.attackers_mask(us, start) & board.bishops
                        and chess.BB_KNIGHT_ATTACKS[end] & CENTER and not context.captures_on_landing(move)):
                    continue
                yield Explanation(move, "rear_knight_clears_bishop_square_on_queen_diagonal",
                                  ("Moving the rear knight makes room for a bishop behind the knight under attack."
                                   " The knight can still reach the center.",),
                                  bindings=(("bishop", bishop), ("queen", queen)), lines=((move,),))
