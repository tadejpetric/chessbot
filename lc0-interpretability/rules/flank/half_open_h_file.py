"""Bringing a rook to a half-open h-file and meeting the attack."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by
from ..registry import rule


def h_file_target(context):
    board = context.board
    us = board.turn
    file = board.pawns & chess.BB_FILE_H
    if not file or file & board.occupied_co[us] or not board.pieces_mask(chess.ROOK, us):
        return None
    return file & (chess.BB_RANK_6 if us else chess.BB_RANK_3)


@rule(when=h_file_target)
def clear_back_rank_for_rook(context):
    board = context.board
    us = board.turn
    king, step, corner = ((chess.G1, chess.G2, chess.H1) if us else (chess.G8, chess.G7, chess.H8))
    move = chess.Move(king, step)
    if (board.king(us) != king or not board.is_legal(move) or board.is_capture(move)
            or board.piece_at(corner)):
        return
    child = context.child(move)
    route = child.attackers_mask(us, corner) & child.rooks & chess.BB_BACKRANKS
    pawn = chess.lsb(context.query(h_file_target))
    if route and not child.occupied & chess.between(corner, pawn):
        yield Explanation(move, "king_clears_back_rank_for_rook_to_attack_h_pawn",
                          ("The king steps forward, clearing the way for the rook"
                           " to attack the h-pawn from the corner.",),
                          bindings=(("rook", chess.lsb(route)), ("pawn", pawn)), lines=((move,),))


@rule(when=h_file_target)
def rook_attacks_h_pawn(context):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    target = context.query(h_file_target)
    for move in context.query(moves_by(chess.ROOK, to_mask=chess.BB_FILE_H, capture=False)):
        start, end = move.from_square, move.to_square
        child = context.child(move)
        if not child.attacks_mask(end) & target or exchange_on(child, end)[0]:
            continue
        if chess.BB_SQUARES[end] & home and chess.BB_SQUARES[start] & home:
            yield Explanation(move, "rook_crosses_back_rank_to_attack_half_open_h_pawn",
                              ("The rook crosses the back rank to attack the h-pawn on the half-open file.",),
                              bindings=(("pawn", chess.lsb(target)),), lines=((move,),))
        if not board.attackers_mask(us, end) & board.pawns:
            continue
        if chess.BB_SQUARES[start] & chess.BB_FILE_H:
            yield Explanation(move, "rook_approaches_h_pawn_on_pawn_supported_square",
                              ("The rook advances down the h-file under pawn cover, keeping pressure on the h-pawn.",),
                              lines=((move,),))
        elif board.attackers_mask(not us, start) & board.pawns:
            yield Explanation(move, "rook_evades_pawn_to_attack_h_pawn_under_pawn_cover",
                              ("The rook escapes the pawn attack, returning to a pawn-protected square"
                               " on the half-open h-file.",), lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, capture=False, to_mask=chess.BB_FILE_G))
def queen_offers_trade_backed_by_h_pawn(context, moves):
    board = context.board
    us = board.turn
    pawns = board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_H
    for move in moves:
        end = move.to_square
        guards = board.attackers_mask(us, end) & pawns
        if not guards:
            continue
        child = context.child(move)
        for take in context.captures_on_landing(move):
            queen = take.from_square
            if (not chess.BB_SQUARES[queen] & board.queens or not board.attacks_mask(queen) & guards
                    or not child.attacks_mask(end) & chess.BB_SQUARES[queen]):
                continue
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=guards, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "queen_offers_trade_on_diagonal_to_own_h_pawn",
                                  ("The queen challenges the opposing queen on its diagonal to the h-pawn."
                                   " A queen exchange would move the pawn off the h-file.",),
                                  lines=((move, take, back),))

                if not board.is_attacked_by(us, back.from_square):
                    yield Explanation(move, "queen_trade_interposes_for_unprotected_h_pawn",
                                      ("The trade offer blocks a direct queen attack on the undefended h-pawn.",),
                                      bindings=(("pawn", back.from_square),), lines=((move, take, back),))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_E, capture=False))
def interpose_on_queen_diagonal(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.QUEEN:
                continue
            child = context.child(move)
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[end]):
                if (not chess.between(take.from_square, back.from_square) & chess.BB_SQUARES[end]
                        or not chess.BB_DIAG_ATTACKS[end][0] & chess.BB_SQUARES[back.from_square]):
                    continue
                target = board.attacks_mask(take.from_square) & board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_H
                if target and child.attackers_mask(us, end) & child.pawns:
                    yield Explanation(move, "e_pawn_blocks_queen_trade_in_front_of_h_pawn",
                                      ("A supported e-pawn move breaks contact between the queens"
                                       " on the diagonal ending at the opposing h-pawn.",),
                                      lines=((move, take, back),))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_F, capture=False))
def drive_off_rook_with_f_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if abs(end - move.from_square) != 16 or not board.attackers_mask(us, end) & board.pawns:
            continue
        targets = chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.ROOK, not us)
        for rook in chess.scan_forward(targets & chess.BB_FILE_G):
            if board.attacks_mask(rook) & board.pieces_mask(chess.BISHOP, us) & chess.BB_KING_ATTACKS[board.king(us)]:
                yield Explanation(move, "f_pawn_drives_rook_off_file_of_sheltering_bishop",
                                  ("The f-pawn advances under pawn cover, attacking the rook"
                                   " that bears down on the bishop beside the king.",),
                                  bindings=(("rook", rook),), lines=((move,),))


@rule(moves=moves_by(chess.KING, to_mask=chess.BB_FILE_H, capture=False))
def king_attacks_invading_rook(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        targets = chess.BB_KING_ATTACKS[end]
        if not (targets & board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_H
                and targets & board.pieces_mask(chess.BISHOP, us)):
            continue
        for rook in chess.scan_forward(targets & board.pieces_mask(chess.ROOK, not us)):
            if not board.is_attacked_by(not us, rook):
                yield Explanation(move, "king_attacks_loose_rook_covering_shelter_pawn_and_bishop",
                                  ("The king attacks an undefended invading rook while covering"
                                   " the h-pawn and bishop.",), bindings=(("rook", rook),), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_saves_invading_rook(context, moves):
    board = context.board
    us = board.turn
    king = board.king(not us)
    for rook in chess.scan_forward(chess.BB_KING_ATTACKS[king] & board.pieces_mask(chess.ROOK, us)):
        if board.is_attacked_by(us, rook):
            continue
        for move in moves:
            if (context.child(move).attacks_mask(move.to_square) & chess.BB_SQUARES[rook]
                    and not context.captures_on_landing(move)):
                yield Explanation(move, "bishop_saves_invading_rook_from_king_capture",
                                  ("The bishop protects the advanced rook against the king"
                                   " without giving up the rook's post.",),
                                  bindings=(("rook", rook),), lines=((move,),))


@rule(moves=moves_by(chess.ROOK, capture=False, to_mask=chess.BB_BACKRANKS))
def prepare_rook_challenge_under_queen_cover(context, moves):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    invaders = board.pieces_mask(chess.ROOK, not us) & third & chess.BB_FILE_G
    if not invaders or not board.pieces_mask(chess.BISHOP, us) & chess.BB_FILE_G:
        return
    for move in moves:
        end = move.to_square
        child = context.child(move)
        if not child.attackers_mask(us, end) & board.bishops or context.captures_on_landing(move):
            continue
        entry = child.attacks_mask(end) & third & ~child.occupied
        for square in chess.scan_forward(entry):
            if (child.attackers_mask(us, square) & child.queens
                    and child.attackers_mask(not us, square) & invaders):
                yield Explanation(move, "back_rank_rook_prepares_to_challenge_invader_under_queen_cover",
                                  ("The rook steps under bishop cover and can advance to challenge"
                                   " the invader on a square covered by the queen.",),
                                  bindings=(("entry", square),), lines=((move,),))


@rule(moves=moves_by(chess.PAWN, to_mask=chess.BB_E4 | chess.BB_E5, capture=False))
def e_pawn_break_into_two_pawns(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if abs(end - move.from_square) != 8:
            continue
        child = context.child(move)
        attackers = child.attackers_mask(not us, end) & child.pawns
        if attackers.bit_count() != 2:
            continue
        for take in context.captures_on_landing(move):
            if not chess.BB_SQUARES[take.from_square] & attackers & chess.BB_FILE_D:
                continue
            after = play(child, take)
            for push in after.generate_legal_moves(from_mask=after.pawns & chess.BB_FILE_D,
                                                   to_mask=chess.BB_SQUARES[take.from_square]):
                targets = chess.BB_PAWN_ATTACKS[us][push.to_square] & board.pieces_mask(chess.PAWN, not us)
                again = play(after, push)
                for pawn in chess.scan_forward(targets):
                    rooks = again.attackers_mask(us, pawn) & again.rooks & chess.BB_RANKS[chess.square_rank(pawn)]
                    if not rooks or not again.attackers_mask(us, push.to_square) & again.queens:
                        continue
                    back = chess.Move(pawn, push.to_square)
                    if not again.is_legal(back):
                        continue
                    final = play(again, back)
                    for queen in final.generate_legal_captures(from_mask=final.queens, to_mask=chess.BB_SQUARES[push.to_square]):
                        yield Explanation(move, "e_pawn_break_clears_d_pawn_advance_to_join_rook",
                                          ("The e-pawn challenges two pawns. A d-pawn capture clears the way"
                                           " for the other d-pawn to join a rook against the pawn chain's base."
                                           " The queen can recapture if that pawn takes.",),
                                          bindings=(("rook", chess.lsb(rooks)), ("base", pawn)),
                                          lines=((move, take, push, back, queen),))
