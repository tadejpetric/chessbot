"""Piece maneuvers around blockaded passers in rook and minor-piece endings."""

import chess

from .core import Explanation
from .queries import EDGE_FILES, moves_by, passed_pawns
from .registry import rule


def rook_ending(context):
    board = context.board
    return not board.queens and chess.popcount(board.rooks) == 2


@rule(when=rook_ending)
def pawn_levers_on_wing(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.PAWN, capture=False)):
        start, end = move.from_square, move.to_square
        if not board.attackers_mask(us, end) & board.pawns:
            continue
        if abs(end - start) == 16 and chess.BB_SQUARES[start] & EDGE_FILES:
            targets = chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.PAWN, not us)
            if targets:
                yield Explanation(move, "supported_edge_lever_in_rook_ending",
                                  ("A two-square edge advance offers a pawn exchange with a pawn ready to recapture.",),
                                  bindings=(("pawn", chess.lsb(targets)),))
        ahead = end + (8 if us else -8)
        if (0 <= ahead < 64 and chess.BB_SQUARES[ahead] & board.pieces_mask(chess.BISHOP, not us)
                and board.attackers_mask(not us, start) & board.pawns):
            yield Explanation(move, "attacked_pawn_advances_against_bishop",
                              ("An attacked pawn escapes under pawn cover immediately in front of a bishop.",),
                              bindings=(("bishop", ahead),))


@rule(when=rook_ending)
def rook_retreats_on_blockade_file(context):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    for move in context.query(moves_by(chess.ROOK, to_mask=home, capture=False)):
        start, end = move.from_square, move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        if not file & chess.BB_SQUARES[start] or context.captures_on_landing(move):
            continue
        for pawn in passed_pawns(board, not us):
            if pawn == start + (8 if us else -8):
                knights = board.pieces_mask(chess.KNIGHT, not us)
                if (knights & chess.BB_KNIGHT_ATTACKS[start]
                        or any(chess.BB_KNIGHT_ATTACKS[knight] & chess.BB_KNIGHT_ATTACKS[start] & ~board.occupied
                               for knight in chess.scan_forward(knights))):
                    yield Explanation(move, "rook_anticipates_knight_attack_on_blockade",
                                      ("The blockading rook retreats from a current or one-move knight attack.",),
                                      bindings=(("pawn", pawn),))
                yield Explanation(move, "rook_releases_blockade_along_file",
                                  ("The rook steps back from the blockade while keeping pressure along the passer's file.",),
                                  bindings=(("pawn", pawn),))
        for pawn in passed_pawns(board, us):
            if file & chess.BB_SQUARES[pawn] and board.attacks_mask(start) & chess.BB_SQUARES[pawn]:
                yield Explanation(move, "rook_returns_home_behind_passer",
                                  ("The rook retreats to the home rank on its passed pawn's file.",),
                                  bindings=(("pawn", pawn),))


@rule(when=rook_ending)
def knight_attacks_blockade(context):
    board = context.board
    us = board.turn
    fifth = chess.BB_RANK_5 if us else chess.BB_RANK_4
    for move in context.query(moves_by(chess.KNIGHT, capture=False)):
        end = move.to_square
        if context.captures_on_landing(move):
            continue
        targets = chess.BB_KNIGHT_ATTACKS[end]
        for pawn in passed_pawns(board, us):
            stop = pawn + (8 if us else -8)
            if not 0 <= stop < 64:
                continue
            if board.piece_type_at(stop) == chess.ROOK and board.color_at(stop) != us and chess.BB_SQUARES[stop] & targets:
                yield Explanation(move, "knight_attacks_blockading_rook",
                                  ("A knight attacks the rook blockading a passed pawn.",),
                                  bindings=(("rook", stop),))
            penultimate = stop + (8 if us else -8)
            if (chess.BB_SQUARES[pawn] & fifth and chess.BB_SQUARES[penultimate] & targets
                    and chess.BB_SQUARES[end] & fifth and board.attackers_mask(us, end) & board.pawns
                    and targets & board.pieces_mask(chess.BISHOP, not us)):
                yield Explanation(move, "knight_outpost_hits_bishop_and_covers_advance",
                                  ("The knight attacks a bishop from a pawn-supported outpost covering the passer's seventh rank entry.",),
                                  bindings=(("advance", penultimate),))


@rule(when=rook_ending)
def bishop_maneuvers_around_passer(context):
    board = context.board
    us = board.turn
    enemy = passed_pawns(board, not us)
    for move in context.query(moves_by(chess.BISHOP, capture=False)):
        start, end = move.from_square, move.to_square
        if context.captures_on_landing(move):
            continue
        child = context.child(move)
        if chess.BB_SQUARES[end] & EDGE_FILES:
            rooks = child.attacks_mask(end) & board.pieces_mask(chess.ROOK, not us)
            if rooks and any(board.attackers_mask(not us, pawn) & rooks for pawn in enemy):
                yield Explanation(move, "edge_bishop_attacks_passer_support",
                                  ("A bishop goes to the edge to attack a rook supporting a passed pawn.",),
                                  bindings=(("rook", chess.lsb(rooks)),))
        for pawn in enemy:
            if (chess.BB_SQUARES[start] & EDGE_FILES and board.attackers_mask(us, end) & board.pawns
                    and chess.square_rank(pawn) == chess.square_rank(end)
                    and chess.square_distance(pawn, end) == 1):
                yield Explanation(move, "bishop_returns_beside_passer",
                                  ("The bishop returns from the edge to a pawn-supported square beside the passer.",),
                                  bindings=(("pawn", pawn),))
            if (child.attacks_mask(end) & chess.BB_SQUARES[pawn]
                    and chess.BB_SQUARES[end] & (chess.BB_RANK_7 if us else chess.BB_RANK_2)):
                yield Explanation(move, "bishop_invasion_attacks_passer",
                                  ("The bishop enters the seventh rank, attacking the passer from behind.",),
                                  bindings=(("pawn", pawn),))


@rule(when=rook_ending)
def rook_evades_on_passer_file(context):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    for move in context.query(moves_by(chess.ROOK, to_mask=third, capture=False)):
        start, end = move.from_square, move.to_square
        if not board.attackers_mask(not us, start) & board.bishops or context.captures_on_landing(move):
            continue
        file = chess.BB_FILES[chess.square_file(end)]
        for pawn in passed_pawns(board, us):
            if (file & chess.BB_SQUARES[start] and file & chess.BB_SQUARES[pawn]
                    and context.child(move).attacks_mask(end) & chess.BB_SQUARES[pawn]):
                yield Explanation(move, "rook_evades_bishop_on_passer_file",
                                  ("The attacked rook stays behind the passer and reaches the third rank.",),
                                  bindings=(("pawn", pawn),))


@rule(when=rook_ending)
def advance_passer_with_check(context):
    board = context.board
    for move in context.query(moves_by(chess.PAWN, capture=False, check=True)):
        if move.from_square in passed_pawns(board, board.turn):
            child = context.child(move)
            for bishop in board.pieces(chess.BISHOP, board.turn):
                revealed = child.attacks_mask(bishop) & ~board.attacks_mask(bishop)
                targets = revealed & board.pieces_mask(chess.BISHOP, not board.turn)
                if targets:
                    yield Explanation(move, "checking_passer_uncovers_bishop_attack",
                                      ("The pawn checks and uncovers an attack on the opposing bishop.",),
                                      bindings=(("bishop", bishop), ("target", chess.lsb(targets))), lines=((move,),))
            yield Explanation(move, "passed_pawn_push_checks",
                              ("A passed pawn advances with check.",), lines=((move,),))


@rule(when=rook_ending)
def king_approaches_passer_or_blockade(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.KING, capture=False)):
        start, end = move.from_square, move.to_square
        new = chess.BB_KING_ATTACKS[end] & ~chess.BB_KING_ATTACKS[start]
        for pawn in passed_pawns(board, not us):
            stop = pawn + (-8 if us else 8)
            if (0 <= stop < 64 and not board.piece_at(stop) and chess.BB_SQUARES[stop] & new
                    and chess.square_rank(end) == (1 if us else 6)):
                yield Explanation(move, "king_covers_passer_stop_square",
                                  ("The king steps to the second rank to control the square in front of the passer.",),
                                  bindings=(("stop", stop),))
        for rook in chess.scan_forward(new & board.pieces_mask(chess.ROOK, us)):
            file = chess.BB_FILES[chess.square_file(rook)]
            if (chess.BB_SQUARES[start] & chess.BB_BACKRANKS
                    and abs(chess.square_file(end) - 3.5) > abs(chess.square_file(start) - 3.5)
                    and any(file & chess.BB_SQUARES[pawn] for pawn in passed_pawns(board, us))):
                yield Explanation(move, "king_leaves_home_to_guard_passer_rook",
                                  ("The king steps out to guard the rook on its passed pawn's file.",),
                                  bindings=(("rook", rook),))
