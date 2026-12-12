"""Pressure on neighboring shelter pawns by queen and bishop."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


def advanced_shelter_pawns(board, color):
    g, h = (chess.G2, chess.H3) if color else (chess.G7, chess.H6)
    if board.piece_at(g) == board.piece_at(h) == chess.Piece(chess.PAWN, color):
        return g, h


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_joins_bishop_attack_on_shelter(context, moves):
    board = context.board
    us = board.turn
    if not (pawns := advanced_shelter_pawns(board, not us)):
        return
    g, h = pawns
    bishops = board.attackers_mask(us, h) & board.bishops
    if not bishops:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        child = context.child(move)
        targets = child.attacks_mask(end)
        if not targets & bishops or context.captures_on_landing(move):
            continue
        if (targets & chess.BB_SQUARES[g] and chess.BB_SQUARES[end] & chess.BB_FILE_G
                and child.is_pinned(not us, g) and not board.is_pinned(not us, g)):
            yield Explanation(move, "queen_pins_g_pawn_guarding_bishop_target_on_h_file",
                              ("The queen pins the g-pawn to the king. It can no longer recapture"
                               " if the bishop takes the h-pawn.",),
                              bindings=(("pinned", g), ("target", h)), lines=((move,),))
        if (targets & chess.BB_SQUARES[h] and targets & board.pieces_mask(chess.ROOK, not us) & chess.BB_BACKRANKS
                and chess.BB_SQUARES[start] & chess.BB_FILE_G):
            yield Explanation(move, "queen_joins_bishop_against_h_pawn_with_tempo_on_back_rank_rook",
                              ("The queen attacks the h-pawn with the bishop and also targets a back-rank rook.",),
                              bindings=(("pawn", h),), lines=((move,),))


@rule(moves=moves_by(chess.KING, to_mask=chess.BB_FILE_H, capture=False))
def unpin_pawn_defending_other_pawn(context, moves):
    board = context.board
    us = board.turn
    if not (pawns := advanced_shelter_pawns(board, us)):
        return
    g, h = pawns
    if not (board.is_pinned(us, g) and board.attackers_mask(not us, g) & board.queens & chess.BB_FILE_G
            and board.attackers_mask(not us, h) & board.bishops):
        return
    for move in moves:
        end = move.to_square
        if chess.square_distance(end, h) != 1 or context.child(move).is_pinned(us, g):
            continue
        for take in context.child(move).generate_legal_captures(from_mask=board.bishops, to_mask=chess.BB_SQUARES[h]):
            back = chess.Move(g, h)
            if play(context.child(move), take).is_legal(back):
                yield Explanation(move, "king_unpins_g_pawn_and_backs_attacked_h_pawn",
                                  ("The king frees its g-pawn from the queen's pin and helps guard the h-pawn."
                                   " A bishop capture now allows a pawn recapture.",), lines=((move, take, back),))
