"""Rooks and bishops around an outside passed pawn."""

import chess

from ..core import Explanation
from ..queries import moves_by, passed_pawns
from ..registry import rule


@rule(moves=moves_by(chess.ROOK, capture=False))
def rook_on_passer_file(context, moves):
    board = context.board
    us = board.turn
    if board.queens:
        return
    for pawn in passed_pawns(context.board, not us):
        file = chess.BB_FILES[chess.square_file(pawn)]
        for move in moves:
            start, end = move.from_square, move.to_square
            if (not chess.BB_SQUARES[end] & file or chess.BB_SQUARES[start] & file
                    or context.captures_on_landing(move)):
                continue
            if not context.child(move).attacks_mask(end) & chess.BB_SQUARES[pawn]:
                continue
            if chess.BB_SQUARES[end] & chess.BB_BACKRANKS and board.attackers_mask(not us, pawn) & board.rooks & file:
                yield Explanation(move, "rook_opposes_rook_backed_passer",
                                  ("A rook confronts a passed pawn supported by a rook on its file.",),
                                  bindings=(("pawn", pawn),))
            if (not board.is_attacked_by(not us, pawn)
                    and chess.square_distance(start, end) == 1
                    and not any(board.attacks_mask(start) & chess.BB_SQUARES[own]
                                for own in passed_pawns(context.board, us))):
                yield Explanation(move, "rook_steps_onto_loose_passer_file",
                                  ("The rook steps one square to attack a loose passed pawn.",),
                                  bindings=(("pawn", pawn),))


@rule(moves=moves_by(chess.PAWN, capture=False))
def passed_pawn_attacks_rook(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        if move.from_square not in passed_pawns(context.board, us) or move.promotion:
            continue
        target = chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.ROOK, not us)
        if target and board.attackers_mask(us, move.from_square) & board.rooks:
            yield Explanation(move, "rook_backed_passer_advances_against_rook",
                              ("A rook-backed passer advances with tempo on the other side's rook.",),
                              bindings=(("rook", chess.lsb(target)),))


@rule(moves=moves_by(chess.ROOK, target=chess.PAWN))
def rook_takes_passer(context, moves):
    for move in moves:
        if move.to_square in passed_pawns(context.board, not context.board.turn) and not context.captures_on_landing(move):
            yield Explanation(move, "rook_takes_passer_without_recapture",
                              ("The rook takes an opposing passed pawn without an immediate recapture.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_blockades_passer(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        pawn = move.to_square + (8 if us else -8)
        if pawn in passed_pawns(context.board, not us) and not context.captures_on_landing(move):
            yield Explanation(move, "bishop_blocks_opposing_passer",
                              ("A bishop blockades a passed pawn.",),
                              bindings=(("pawn", pawn),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def rook_invades_against_knight(context, moves):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    if board.queens:
        return
    for move in moves:
        end = move.to_square
        if (not chess.BB_SQUARES[end] & seventh or context.captures_on_landing(move)
                or chess.BB_SQUARES[move.from_square] & seventh):
            continue
        knights = context.child(move).attacks_mask(end) & board.pieces_mask(chess.KNIGHT, not us) & seventh
        if knights:
            yield Explanation(move, "rook_invades_seventh_attacking_knight",
                              ("The rook penetrates to the seventh with an attack on a knight.",),
                              bindings=(("knight", chess.lsb(knights)),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_skewers_rook_and_bishop(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        rooks = context.child(move).attacks_mask(end) & board.pieces_mask(chess.ROOK, not us)
        for bishop in board.pieces(chess.BISHOP, not us):
            if chess.between(end, bishop) & rooks and not context.captures_on_landing(move):
                yield Explanation(move, "bishop_skewers_rook_and_bishop",
                                  ("A bishop attacks a rook with a bishop behind it.",),
                                  bindings=(("bishop", bishop),))


@rule(moves=moves_by(chess.BISHOP, target=chess.PAWN, to_mask=chess.BB_FILE_A | chess.BB_FILE_H))
def bishop_creates_outside_passer(context, moves):
    board = context.board
    us = board.turn
    if board.queens:
        return
    for move in moves:
        end = move.to_square
        pawn = end - (8 if us else -8)
        child = context.child(move)
        targets = child.attacks_mask(end) & board.pieces_mask(chess.ROOK, not us)
        if targets and pawn in passed_pawns(child, us) and not context.captures_on_landing(move):
            yield Explanation(move, "bishop_removes_passer_blocker_with_tempo_on_rook",
                              ("The bishop takes the pawn blocking its own outside pawn and attacks a rook.",),
                              bindings=(("pawn", pawn), ("rook", chess.lsb(targets))))


@rule(moves=moves_by(chess.ROOK, capture=False, to_mask=chess.BB_FILE_A | chess.BB_FILE_H))
def rook_against_outside_passer(context, moves):
    board = context.board
    us = board.turn
    if board.queens:
        return
    for pawn in passed_pawns(board, not us):
        file = chess.BB_FILES[chess.square_file(pawn)]
        if not chess.BB_SQUARES[pawn] & (chess.BB_RANK_4 | chess.BB_RANK_3 | chess.BB_RANK_2
                                           if us else chess.BB_RANK_5 | chess.BB_RANK_6 | chess.BB_RANK_7):
            continue
        for move in moves:
            start, end = move.from_square, move.to_square
            if (not chess.BB_SQUARES[end] & file or chess.square_rank(start) != chess.square_rank(end)
                    or context.captures_on_landing(move)):
                continue
            child = context.child(move)
            attacks = child.attacks_mask(end)
            if attacks & chess.BB_SQUARES[pawn]:
                if (end < pawn) == us:
                    yield Explanation(move, "rook_blockades_advanced_outside_passer_from_front",
                                      ("The rook moves in front of the advanced outside passer, attacking it down the file.",),
                                      bindings=(("pawn", pawn),))
                elif attacks & board.pieces_mask(chess.KNIGHT, not us):
                    yield Explanation(move, "rook_attacks_outside_passer_from_behind_and_keeps_knight_target",
                                      ("The rook attacks the passed pawn from behind and a knight along the rank.",),
                                      bindings=(("pawn", pawn),))
            blocker = pawn - (8 if us else -8)
            if (chess.BB_SQUARES[blocker] & attacks & board.pieces_mask(chess.BISHOP, not us)
                    and board.attackers_mask(not us, start) & chess.BB_SQUARES[blocker]):
                yield Explanation(move, "rook_counterattacks_bishop_in_front_of_outside_passer",
                                  ("The rook escapes the bishop and attacks it on the passed pawn's file.",),
                                  bindings=(("pawn", pawn), ("bishop", blocker)))


@rule(moves=moves_by(chess.ROOK, capture=False, to_mask=chess.BB_FILE_A | chess.BB_FILE_H))
def front_rook_behind_passer(context, moves):
    board = context.board
    us = board.turn
    if board.queens:
        return
    for pawn in passed_pawns(board, us):
        if (chess.square_rank(pawn) if us else 7 - chess.square_rank(pawn)) < 5:
            continue
        for move in moves:
            start, end = move.from_square, move.to_square
            if chess.square_file(end) != chess.square_file(pawn) or (end < pawn) != us:
                continue
            file = chess.BB_FILES[chess.square_file(start)]
            for rear in chess.scan_forward(board.attackers_mask(us, start) & board.rooks & file):
                if ((rear < start) == us and pawn in context.child(move).attacks(end)
                        and not context.captures_on_landing(move)):
                    yield Explanation(move, "front_rook_moves_behind_advanced_outside_passer",
                                      ("The front rook backs the passer while its partner keeps the original file.",),
                                      bindings=(("pawn", pawn), ("rear", rear)))


@rule(moves=moves_by(chess.BISHOP, capture=False, from_mask=chess.BB_FILE_A | chess.BB_FILE_H))
def bishop_leaves_passer_path(context, moves):
    board = context.board
    us = board.turn
    if board.queens:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        pawn = start - (8 if us else -8)
        if (pawn not in passed_pawns(board, us)
                or not board.attackers_mask(us, end) & board.pawns):
            continue
        child = context.child(move)
        for target in chess.scan_forward(child.attacks_mask(end) & board.pieces_mask(chess.PAWN, us)):
            if (chess.square_rank(target) > chess.square_rank(end)) == us and child.attackers_mask(not us, target) & board.pawns:
                yield Explanation(move, "bishop_clears_outside_passer_while_guarding_attacked_pawn",
                                  ("The bishop leaves the passer a clear path and covers another pawn under pawn attack.",),
                                  bindings=(("pawn", pawn), ("defended", target)))
