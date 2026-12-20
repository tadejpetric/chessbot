"""Coordinating a recapture, a central knight and an open rook file."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, in_check, moves_by
from ..registry import rule


@rule(when=in_check)
def rook_replaces_rook_on_open_file(context):
    board = context.board
    checkers = board.checkers_mask() & board.rooks
    if not checkers:
        return
    for move in context.query(moves_by(chess.ROOK, to_mask=checkers)):
        end = move.to_square
        if not board.is_capture(move) or board.pawns & chess.BB_FILES[chess.square_file(end)]:
            continue
        if context.captures_on_landing(move):
            continue
        alternatives = tuple((back,) for back in board.generate_legal_captures(
            from_mask=board.kings | board.bishops, to_mask=chess.BB_SQUARES[end]))
        if alternatives:
            yield Explanation(move, "rook_recaptures_checking_rook_on_open_file",
                              ("The rook can take the checking rook and keep the open file."
                               " The king or bishop can stay in place.",),
                              lines=((move,), *alternatives))


@rule(moves=moves_by(chess.KNIGHT, to_mask=CENTER, capture=False))
def knight_clears_rook_against_bishop(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        file = chess.BB_FILES[chess.square_file(start)]
        rooks = board.attackers_mask(us, start) & board.rooks & file
        cover = board.attackers_mask(us, end) & board.pawns & CENTER
        if not rooks or not cover or board.pawns & file:
            continue
        child = context.child(move)
        for take in context.captures_on_landing(move):
            bishop = chess.BB_SQUARES[take.from_square] & board.bishops & file
            if (not bishop or not child.attackers_mask(us, take.from_square) & rooks
                    or child.attackers_mask(not us, take.from_square) & child.kings):
                continue
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=cover, to_mask=chess.BB_SQUARES[end]):
                if not exchange_on(play(after, back), end)[0]:
                    yield Explanation(move, "central_knight_uncovers_rook_against_bishop_with_pawn_recapture",
                                      ("The knight clears the open file for the rook against a bishop outside the king's cover."
                                       " If that bishop takes the knight a central pawn can safely recapture.",),
                                      lines=((move, take, back),), bindings=(("rook", chess.lsb(rooks)),))


@rule(moves=moves_by(chess.QUEEN, from_mask=chess.BB_BACKRANKS, to_mask=chess.BB_BACKRANKS, capture=False))
def queen_covers_third_rank_pawn_with_kingside_route(context, moves):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    sixth = chess.BB_RANK_6 if us else chess.BB_RANK_3
    enemy = board.pieces_mask(chess.PAWN, not us) & sixth & chess.BB_FILE_G
    if not enemy or not board.attackers_mask(us, chess.lsb(enemy)) & board.bishops:
        return
    shield = board.pieces_mask(chess.PAWN, us) & third & chess.BB_FILE_E
    entry = chess.G3 if us else chess.G6
    if not shield or board.piece_at(entry):
        return
    for move in moves:
        child = context.child(move)
        guarded = child.attacks_mask(move.to_square)
        if (guarded & shield and guarded & chess.BB_SQUARES[entry]
                and guarded & child.pieces_mask(chess.KNIGHT, us) & third and not context.captures_on_landing(move)):
            yield Explanation(move, "queen_guards_e_pawn_and_knight_with_route_to_g_file",
                              ("The queen covers the e-pawn and a knight on the third rank."
                               " Its other diagonal reaches the g-file where a bishop attacks the advanced pawn.",),
                              bindings=(("entry", entry), ("pawn", chess.lsb(shield))), lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_route_to_center_between_doubled_pawns(context, moves):
    board = context.board
    us = board.turn
    third, fifth = (chess.BB_E3, chess.BB_E5) if us else (chess.BB_E6, chess.BB_E4)
    if board.pieces_mask(chess.PAWN, us) & (third | fifth) != third | fifth:
        return
    center = chess.D4 if us else chess.D5
    target = board.pieces_mask(chess.PAWN, not us) & chess.BB_KNIGHT_ATTACKS[center] & chess.BB_FILE_E
    if board.piece_at(center) or not target:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        if exchange_on(context.child(move), end)[0]:
            continue
        if (board.attackers_mask(not us, start) & board.pawns
                and chess.BB_KNIGHT_ATTACKS[start] & target
                and chess.BB_KNIGHT_ATTACKS[end] & chess.BB_SQUARES[center]):
            yield Explanation(move, "knight_retreat_keeps_route_to_attack_e_pawn_from_center",
                              ("The knight escapes a pawn with a route back to the central square"
                               " protected by the rear e-pawn. From there it can attack the opposing e-pawn again.",),
                              bindings=(("center", center), ("target", chess.lsb(target))), lines=((move,),))
        if end == center:
            yield Explanation(move, "knight_occupies_center_beside_doubled_pawns_attacking_e_pawn",
                              ("The knight occupies the central d-file square under cover"
                               " from the rear e-pawn, attacking the opposing e-pawn.",),
                              bindings=(("target", chess.lsb(target)),), lines=((move,),))
