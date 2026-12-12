"""Defending the g-pawn or using it to back an f-pawn break."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by
from ..registry import rule


def queen_against_g_pawn(context):
    board = context.board
    us = board.turn
    pawn = chess.G4 if us else chess.G5
    if board.piece_at(pawn) == chess.Piece(chess.PAWN, us):
        return board.attackers_mask(not us, pawn) & board.queens
    return chess.BB_EMPTY


@rule(when=queen_against_g_pawn)
def edge_pawn_supports_g_pawn(context):
    board = context.board
    us = board.turn
    pawn = chess.G4 if us else chess.G5
    landing = chess.H3 if us else chess.H6
    step = chess.Move(chess.H2 if us else chess.H7, landing)
    if (board.piece_type_at(step.from_square) != chess.PAWN or not board.is_legal(step)
            or board.is_capture(step) or context.captures_on_landing(step)):
        return
    enemy = board.attackers_mask(not us, pawn)
    if board.is_attacked_by(us, pawn) and not enemy & board.pawns & chess.BB_FILE_H:
        return
    child = context.child(step)
    recapture = chess.Move(landing, pawn)
    lines = []
    attackers = context.query(queen_against_g_pawn) | (board.pawns & chess.BB_FILE_H)
    for take in child.generate_legal_captures(from_mask=attackers, to_mask=chess.BB_SQUARES[pawn]):
        after = play(child, take)
        if not after.is_legal(recapture) or exchange_on(play(after, recapture), pawn)[0]:
            return
        lines.append((step, take, recapture))
    if lines:
        yield Explanation(step, "h_pawn_reinforces_g_pawn_under_queen_pressure",
                          ("The h-pawn backs the g-pawn under queen pressure."
                           " It can recapture after a queen or h-pawn capture.",),
                          lines=tuple(lines))


@rule(when=queen_against_g_pawn)
def queen_escapes_invader(context):
    board = context.board
    us = board.turn
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    pawns = board.pieces_mask(chess.PAWN, us)
    for move in context.query(moves_by(chess.QUEEN, from_mask=second, capture=False)):
        start, end = move.from_square, move.to_square
        if not board.attackers_mask(not us, start) & board.rooks & second:
            continue
        targets = context.child(move).attacks_mask(end) & pawns
        if (targets & chess.BB_FILE_F and targets & chess.BB_FILE_G
                and chess.BB_SQUARES[end] & chess.BB_FILE_F and not context.captures_on_landing(move)):
            yield Explanation(move, "queen_evades_invading_rook_behind_f_pawn_covering_g_pawn",
                              ("The queen evades the rook, supports the f-pawn from behind"
                               " and keeps the g-pawn covered against the opposing queen.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN, from_mask=chess.BB_FILE_H, to_mask=chess.BB_FILE_G))
def edge_capture_with_queen_behind(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if (not board.attackers_mask(us, end) & board.queens
                or not board.attackers_mask(not us, end) & board.queens):
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.QUEEN:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[end]):
                if not exchange_on(play(after, back), end)[0]:
                    yield Explanation(move, "h_pawn_takes_between_queens_with_safe_queen_recapture",
                                      ("The h-pawn takes on a square contested by both queens."
                                       " The friendly queen covers a recapture.",), lines=((move, take, back),))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_F, capture=False))
def g_pawn_backs_break(context, moves):
    board = context.board
    us = board.turn
    fifth = chess.BB_RANK_5 if us else chess.BB_RANK_4
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    for move in moves:
        start, end = move.from_square, move.to_square
        if (not chess.BB_SQUARES[end] & fifth or abs(end - start) != 8
                or not board.attackers_mask(us, end) & board.pawns & chess.BB_FILE_G):
            continue
        child = context.child(move)
        targets = child.attacks_mask(end) & board.occupied_co[not us]
        if (targets & board.pawns & chess.BB_FILE_E
                and board.attackers_mask(us, start) & board.bishops
                and any(board.attackers_mask(not us, q) & board.rooks
                        for q in chess.scan_forward(board.pieces_mask(chess.QUEEN, not us) & second))):
            for take in context.captures_on_landing(move):
                if not chess.BB_SQUARES[take.from_square] & board.pawns & chess.BB_FILE_E:
                    continue
                after = play(child, take)
                for back in after.generate_legal_captures(from_mask=after.pawns & chess.BB_FILE_G,
                                                         to_mask=chess.BB_SQUARES[end]):
                    yield Explanation(move, "g_pawn_backs_f_pawn_break_opening_bishop_diagonal_against_invasion",
                                      ("Facing a rook-backed queen on the second rank, the f-pawn challenges the e-pawn"
                                       " and clears the bishop's diagonal. The g-pawn can recapture.",),
                                      lines=((move, take, back),))
        if (not targets & board.queens or not child.attackers_mask(us, end) & board.queens & chess.BB_FILE_F):
            continue
        loss, line = exchange_on(child, end)
        if not loss and line:
            yield Explanation(move, "queen_and_g_pawn_back_f_pawn_attack_on_queen",
                              ("The f-pawn attacks the queen with support from its queen and the g-pawn."
                               " The exchange on that square costs no material.",), lines=((move, *line),))


@rule(moves=moves_by(chess.KNIGHT, to_mask=chess.BB_BACKRANKS, capture=False))
def knight_blocks_wing_advance(context, moves):
    board = context.board
    us = board.turn
    if not board.queens:
        return
    for move in moves:
        end = move.to_square
        attacks = chess.BB_KNIGHT_ATTACKS[end]
        if (not board.attackers_mask(us, end) & board.kings or context.captures_on_landing(move)
                or not attacks & board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_E):
            continue
        child = context.child(move)
        for push in child.generate_legal_moves(from_mask=board.pawns & chess.BB_FILE_G, to_mask=attacks):
            if child.is_capture(push) or not board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_G:
                continue
            after = play(child, push)
            capture = chess.Move(end, push.to_square)
            if after.is_legal(capture) and not exchange_on(play(after, capture), push.to_square)[0]:
                yield Explanation(move, "knight_returns_beside_king_covering_e_pawn_and_g_pawn_advance",
                                  ("The knight retreats beside its king, guards the e-pawn"
                                   " and can safely take the advancing g-pawn.",), lines=((move, push, capture),))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_G, capture=False))
def pawn_lures_knight_into_queen_attack(context, moves):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.QUEEN, us):
        return
    for move in moves:
        end = move.to_square
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.KNIGHT:
                continue
            bishops = chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.BISHOP, us)
            if not bishops:
                continue
            after = play(context.child(move), take)
            for attack in after.generate_legal_moves(from_mask=after.queens, to_mask=chess.BB_FILE_G):
                if after.is_capture(attack) or not chess.between(attack.to_square, end) & chess.BB_SQUARES[move.from_square]:
                    continue
                counter = play(after, attack)
                targets = counter.attacks_mask(attack.to_square)
                if not targets & chess.BB_SQUARES[end] or not targets & bishops or exchange_on(counter, attack.to_square)[0]:
                    continue
                for win in counter.generate_legal_captures(from_mask=chess.BB_SQUARES[end], to_mask=targets & bishops):
                    back = chess.Move(attack.to_square, win.to_square)
                    last = play(counter, win)
                    if last.is_legal(back) and not exchange_on(play(last, back), back.to_square)[0]:
                        yield Explanation(move, "g_pawn_offer_lets_queen_attack_knight_and_cover_bishop",
                                          ("After a knight takes the offered pawn the queen can attack it"
                                           " through the vacated square and cover the bishop it threatens.",),
                                          lines=((move, take, attack, win, back),))
