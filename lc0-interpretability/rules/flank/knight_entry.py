"""Preparing a knight entry on the sixth rank with the a-pawn."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


def possible_entry(board, us):
    """The c-file knight could fork the corner rook and a back-rank minor piece."""
    entry = chess.B6 if us else chess.B3
    targets = chess.BB_KNIGHT_ATTACKS[entry] & board.occupied_co[not us] & chess.BB_BACKRANKS
    if not (targets & board.rooks & chess.BB_CORNERS and targets & (board.bishops | board.knights)):
        return None
    if board.attackers_mask(us, entry) & board.knights & chess.BB_FILE_C:
        return entry


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_A, capture=False))
def prepare_knight_entry(context, moves):
    board = context.board
    us = board.turn
    entry = possible_entry(board, us)
    if entry is None:
        return
    for move in moves:
        end = move.to_square
        if not context.child(move).attackers_mask(us, end) & board.rooks & chess.BB_FILE_A:
            continue
        if abs(end - move.from_square) == 16:
            step = end + (8 if us else -8)
            if (not board.piece_at(step) and chess.BB_PAWN_ATTACKS[us][step] & chess.BB_SQUARES[entry]
                    and board.pieces_mask(chess.KNIGHT, us) & chess.BB_FILE_C & chess.BB_RANKS[chess.square_rank(end)]):
                yield Explanation(move, "a_pawn_prepares_support_for_knight_fork",
                                  ("A second step would support the knight's entry against the corner rook"
                                   " and a minor piece.",),
                                  bindings=(("entry", entry),), lines=((move,),))
        elif chess.BB_PAWN_ATTACKS[us][end] & chess.BB_SQUARES[entry] and board.piece_at(entry) == chess.Piece(chess.PAWN, not us):
            yield Explanation(move, "a_pawn_attacks_pawn_on_knight_entry_square",
                              ("The a-pawn attacks the b-pawn on the square where a knight could fork two pieces.",),
                              bindings=(("entry", entry),), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS & chess.BB_FILE_C, capture=False))
def develop_before_knight_invasion(context, moves):
    board = context.board
    us = board.turn
    if possible_entry(board, not us) is None:
        return
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end] & chess.BB_FILE_D or context.captures_on_landing(move):
            continue
        targets = context.child(move).attacks_mask(end)
        if (targets & chess.BB_FILE_B & (chess.BB_RANK_4 if us else chess.BB_RANK_5)
                and targets & board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_F):
            yield Explanation(move, "bishop_leaves_knight_fork_covering_queenside_expansion",
                              ("The bishop leaves the potential fork, covers the b-pawn's advance"
                               " and keeps contact with the f-pawn.",), lines=((move,),))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_A, capture=False))
def support_b_pawn_chase(context, moves):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    for move in moves:
        end = move.to_square
        if abs(end - move.from_square) != 8:
            continue
        for step in chess.scan_forward(chess.BB_PAWN_ATTACKS[us][end]):
            start = step + (-8 if us else 8)
            if not (chess.BB_SQUARES[start] & own and chess.BB_SQUARES[start] & chess.BB_FILE_B):
                continue
            knights = chess.BB_PAWN_ATTACKS[us][step] & board.pieces_mask(chess.KNIGHT, not us)
            if (not board.piece_at(step) and knights and chess.BB_KING_ATTACKS[step] & own & chess.BB_FILE_C
                    and board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_A & chess.BB_RANKS[chess.square_rank(chess.lsb(knights))]):
                yield Explanation(move, "a_pawn_backs_b_pawn_chase_against_knight",
                                  ("The a-pawn supports a b-pawn advance that would attack a knight"
                                   " and meet the enemy a-pawn.",),
                                  bindings=(("entry", step), ("knight", chess.lsb(knights))), lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, capture=False, to_mask=chess.BB_FILE_B))
def invade_with_knight(context, moves):
    board = context.board
    us = board.turn
    entry = possible_entry(board, us)
    for move in moves:
        if move.to_square != entry or not board.attackers_mask(us, entry) & board.pawns & chess.BB_FILE_A:
            continue
        if not board.attackers_mask(not us, move.from_square) & board.pawns:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.QUEEN:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=board.pawns & chess.BB_FILE_A,
                                                     to_mask=chess.BB_SQUARES[entry]):
                yield Explanation(move, "chased_knight_forks_corner_rook_under_a_pawn_cover",
                                  ("The chased knight forks the corner rook and a minor piece."
                                   " A queen capture loses the queen to the a-pawn.",),
                                  lines=((move, take, back),))


@rule(moves=moves_by(chess.ROOK, from_mask=chess.BB_CORNERS, capture=False))
def counterattack_forking_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        child = context.child(move)
        targets = child.attacks_mask(end)
        for knight in chess.scan_forward(board.attackers_mask(not us, start) & board.knights & targets):
            if (targets & chess.BB_KNIGHT_ATTACKS[knight] & board.occupied_co[us] & (board.bishops | board.knights)
                    and not context.captures_on_landing(move)):
                yield Explanation(move, "corner_rook_escapes_fork_attacking_knight_and_covering_minor",
                                  ("The rook evades the fork, attacks the knight and covers the other target.",),
                                  bindings=(("knight", knight),), lines=((move,),))
