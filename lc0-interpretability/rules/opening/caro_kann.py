"""Development around the d4–e5 chain after ...c6 and ...d5."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


def supported_d_pawn(board, color):
    center = chess.D4 if color else chess.D5
    return (board.piece_at(center) == chess.Piece(chess.PAWN, color)
            and board.attackers_mask(color, center) & board.pawns & chess.BB_FILE_C)


def pawn_chain(board, color):
    base, head = (chess.D4, chess.E5) if color else (chess.D5, chess.E4)
    return (supported_d_pawn(board, not color)
            and board.piece_at(base) == board.piece_at(head) == chess.Piece(chess.PAWN, color))


def has_chain(context):
    return pawn_chain(context.board, context.board.turn)


def faces_chain(context):
    return pawn_chain(context.board, not context.board.turn)


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_E4 | chess.BB_E5, capture=False))
def build_chain_opposite_c_pawn_support(context, moves):
    board = context.board
    us = board.turn
    opponent_home = chess.E7 if us else chess.E2
    if board.piece_at(opponent_home) != chess.Piece(chess.PAWN, not us):
        return
    for move in moves:
        if pawn_chain(context.child(move), us) and not context.captures_on_landing(move):
            yield Explanation(move, "e_pawn_advances_against_d_pawn_with_c_pawn_support",
                              ("The e-pawn avoids the exchange, forming a chain with the d-pawn"
                               " while the opponent's c-pawn backs the center.",), lines=((move,),))


@rule(when=faces_chain)
def bishop_outside_pawn_chain(context):
    board = context.board
    us = board.turn
    home, third, bishop = (chess.E2, chess.E3, chess.F4) if us else (chess.E7, chess.E6, chess.F5)
    if board.piece_at(home) != chess.Piece(chess.PAWN, us):
        return
    for move in context.query(moves_by(chess.BISHOP, from_mask=chess.BB_FILE_C & chess.BB_BACKRANKS)):
        if move.to_square == bishop and not board.is_capture(move) and not context.captures_on_landing(move):
            yield Explanation(move, "queen_bishop_develops_before_e_pawn_closes_diagonal",
                              ("The bishop develops outside the pawn chain before the e-pawn can close its diagonal."
                               " The eventual e-pawn advance will support it.",), lines=((move,),))
    step = chess.Move(home, third)
    if board.piece_at(bishop) == chess.Piece(chess.BISHOP, us) and board.is_legal(step):
        yield Explanation(step, "e_pawn_backs_developed_bishop_and_d_pawn_against_advance",
                          ("Now the e-pawn can reinforce both the bishop outside the chain and the d-pawn.",),
                          lines=((step,),))


@rule(when=has_chain)
def develop_behind_advanced_chain(context):
    board = context.board
    us = board.turn
    if board.has_kingside_castling_rights(us):
        for move in board.generate_castling_moves():
            if board.is_kingside_castling(move):
                yield Explanation(move, "castle_behind_advanced_chain_before_c_pawn_break",
                                  ("The king can castle before the c-pawn challenges the opposing d-pawn.",),
                                  lines=((move,),))
    bishop = chess.F5 if us else chess.F4
    if board.piece_at(bishop) != chess.Piece(chess.BISHOP, not us):
        return
    home, second, third = ((chess.BB_RANK_1, chess.BB_RANK_2, chess.BB_RANK_3) if us
                           else (chess.BB_RANK_8, chess.BB_RANK_7, chess.BB_RANK_6))
    for move in context.query(moves_by(chess.KNIGHT, from_mask=home & chess.BB_FILE_G,
                                      to_mask=third & chess.BB_FILE_F, capture=False)):
        if not context.captures_on_landing(move):
            yield Explanation(move, "king_knight_develops_to_back_both_pawns_in_advanced_chain",
                              ("The knight backs both central pawns facing a bishop outside the opposing chain.",),
                              lines=((move,),))
    for move in context.query(moves_by(chess.BISHOP, from_mask=home & chess.BB_FILE_F,
                                      to_mask=second & chess.BB_FILE_E, capture=False)):
        if board.pieces_mask(chess.KNIGHT, us) & third & chess.BB_FILE_F and not context.captures_on_landing(move):
            yield Explanation(move, "bishop_develops_behind_chain_covering_king_knight",
                              ("The bishop protects the knight supporting the chain and avoids a bishop exchange"
                               " on the d-file.",), lines=((move,),))
    for move in context.query(moves_by(chess.PAWN, from_mask=second & chess.BB_FILE_C, to_mask=third, capture=False)):
        if (board.pieces_mask(chess.KNIGHT, not us) & chess.BB_FILE_E & (chess.BB_RANK_7 if us else chess.BB_RANK_2)
                and board.pieces_mask(chess.PAWN, us) & second & chess.BB_FILE_B):
            yield Explanation(move, "c_pawn_extends_advanced_chain_against_king_knight_development",
                              ("The c-pawn extends the chain under b-pawn cover after the opposing knight"
                               " develops behind the e-pawn.",), lines=((move,),))

    fourth = chess.BB_RANK_4 if us else chess.BB_RANK_5
    for move in context.query(moves_by(chess.PAWN, from_mask=second & chess.BB_FILE_C, to_mask=fourth, capture=False)):
        if board.attackers_mask(us, move.to_square) & board.pawns & chess.BB_FILE_B:
            child = context.child(move)
            for take in context.captures_on_landing(move):
                if not chess.BB_SQUARES[take.from_square] & board.pawns & chess.BB_FILE_D:
                    continue
                after = play(child, take)
                for back in after.generate_legal_captures(from_mask=after.pawns & chess.BB_FILE_B,
                                                         to_mask=chess.BB_SQUARES[move.to_square]):
                    yield Explanation(move, "b_pawn_supports_c_pawn_break_beside_advanced_chain",
                                      ("With the b-pawn already advanced, the c-pawn can challenge the d-pawn"
                                       " and be replaced by the b-pawn after an exchange.",),
                                      lines=((move, take, back),))


@rule(when=faces_chain)
def knight_route_around_pawn_chain(context):
    board = context.board
    us = board.turn
    home, step, entry, blocked = ((chess.G1, chess.E2, chess.G3, chess.F3) if us
                                  else (chess.G8, chess.E7, chess.G6, chess.F6))
    pawn = chess.E3 if us else chess.E6
    if board.piece_at(pawn) != chess.Piece(chess.PAWN, us):
        return
    develop = chess.Move(home, step)
    jump = chess.Move(step, entry)
    if (board.piece_at(home) == chess.Piece(chess.KNIGHT, us) and board.is_legal(develop)
            and not board.is_capture(develop) and not context.captures_on_landing(develop)
            and board.attackers_mask(not us, blocked) & board.pawns and not board.piece_at(entry)):
        yield Explanation(develop, "king_knight_develops_inside_advanced_pawn_attack",
                          ("The advanced pawn controls the natural f-file post."
                           " The knight takes the inner route toward the g-file.",),
                          bindings=(("entry", entry),), lines=((develop,),))
    if (board.piece_at(step) == chess.Piece(chess.KNIGHT, us) and board.is_legal(jump)
            and not board.is_capture(jump) and not context.captures_on_landing(jump)
            and board.pieces_mask(chess.BISHOP, us) & chess.BB_BACKRANKS & chess.BB_FILE_F):
        yield Explanation(jump, "knight_reaches_g_file_pressing_advanced_pawn_and_releasing_bishop",
                          ("The knight goes around the pawn chain, attacks its head and frees the king bishop.",),
                          lines=((jump,),))


def bishop_blocked_by_knight(board, color):
    bishop, knight = (chess.F4, chess.G3) if color else (chess.F5, chess.G6)
    return (board.piece_at(bishop) == chess.Piece(chess.BISHOP, color)
            and board.piece_at(knight) == chess.Piece(chess.KNIGHT, color))


@rule(when=has_chain)
def knight_opens_bishop_routes(context):
    board = context.board
    us = board.turn
    if not bishop_blocked_by_knight(board, not us):
        return
    knight, back, bishop, entry = ((chess.F3, chess.E1, chess.E2, chess.G4) if us
                                   else (chess.F6, chess.E8, chess.E7, chess.G5))
    move = chess.Move(knight, back)
    if (board.piece_at(knight) != chess.Piece(chess.KNIGHT, us) or not board.is_legal(move)
            or board.piece_at(bishop) != chess.Piece(chess.BISHOP, us) or board.is_capture(move)
            or context.captures_on_landing(move)):
        return
    child = context.child(move)
    if (child.attacks_mask(bishop) & chess.BB_SQUARES[entry]
            and child.attacks_mask(back) & child.attacks_mask(bishop) & chess.BB_FILE_D):
        yield Explanation(move, "knight_retreat_opens_bishop_diagonal_for_g_pawn_chase",
                          ("The retreat opens the king bishop's diagonal to the g-pawn advance."
                           " The knight can also back a bishop exchange on the d-file.",),
                          bindings=(("entry", entry),), lines=((move,),))


@rule(when=has_chain)
def g_pawn_chases_blocked_bishop(context):
    board = context.board
    us = board.turn
    if not bishop_blocked_by_knight(board, not us):
        return
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_G, capture=False)):
        end = move.to_square
        if abs(end - move.from_square) != 16:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.BISHOP:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.bishops, to_mask=chess.BB_SQUARES[end]):
                if not any(play(after, back).generate_legal_captures(to_mask=chess.BB_SQUARES[end])):
                    yield Explanation(move, "g_pawn_chases_bishop_with_knight_obstructing_retreat",
                                      ("A knight occupies the bishop's retreat square. If the bishop takes the g-pawn,"
                                       " the other bishop takes without a recapture.",), lines=((move, take, back),))


@rule(when=faces_chain)
def clear_retreat_before_pawn_chase(context):
    board = context.board
    us = board.turn
    if not bishop_blocked_by_knight(board, us):
        return
    back, knight, bishop = (chess.E2, chess.G3, chess.F4) if us else (chess.E7, chess.G6, chess.F5)
    move = chess.Move(knight, back)
    if not board.is_legal(move) or board.is_capture(move) or context.captures_on_landing(move):
        return
    child = context.child(move)
    for push in child.generate_legal_moves(from_mask=child.pawns & chess.BB_FILE_G):
        end = push.to_square
        if (abs(end - push.from_square) != 16
                or not child.attackers_mask(not us, end) & child.bishops
                or not chess.BB_PAWN_ATTACKS[not us][end] & chess.BB_SQUARES[bishop]):
            continue
        retreat = chess.Move(bishop, knight)
        after = play(child, push)
        if after.is_legal(retreat):
            yield Explanation(move, "knight_returns_to_clear_bishop_retreat_before_g_pawn_chase",
                              ("The knight stays in touch with the bishop while clearing a retreat"
                               " if the opponent advances the bishop-backed g-pawn.",), lines=((move, push, retreat),))


@rule(when=has_chain)
def offer_bishop_exchange_in_front_of_queen(context):
    board = context.board
    for move in context.query(moves_by(chess.BISHOP, from_mask=chess.BB_FILE_E,
                                      to_mask=chess.BB_FILE_D, capture=False)):
        if not board.attackers_mask(board.turn, move.to_square) & board.queens & chess.BB_FILE_D:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.BISHOP or not chess.BB_SQUARES[take.from_square] & chess.BB_FILE_F:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[move.to_square]):
                if not any(play(after, back).generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
                    yield Explanation(move, "bishop_challenges_outside_bishop_with_safe_queen_recapture",
                                      ("The king bishop offers an exchange against the bishop outside the chain."
                                       " The queen can recapture safely on the d-file.",),
                                      lines=((move, take, back),))
