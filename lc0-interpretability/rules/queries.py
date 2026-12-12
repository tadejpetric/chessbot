"""Shared legal move selectors and chess relations used across motif families."""

from functools import cache

import chess

from .geometry import play


CENTER = chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5
EDGE_FILES = chess.BB_FILE_A | chess.BB_FILE_H
FLANK_FILES = chess.BB_ALL & ~(chess.BB_FILE_D | chess.BB_FILE_E)


@cache
def moves_by(piece, *, capture=None, target=None, check=None, from_mask=chess.BB_ALL, to_mask=chess.BB_ALL):
    """Build a shared query. Only the selector itself is cached across roots.

    'target' requires an occupied destination of that type. En passant is
    included in capture=True, but has an empty destination.
    """
    def select(context):
        board = context.board
        destinations = to_mask
        if target is not None:
            destinations &= board.pieces_mask(target, not board.turn)
        if not destinations:
            return ()
        return tuple(move for move in context.moves_by_piece.get(piece, ())
                     if chess.BB_SQUARES[move.from_square] & from_mask
                     and chess.BB_SQUARES[move.to_square] & destinations
                     and (capture is None or board.is_capture(move) == capture)
                     and (check is None or (move in context.checking_moves) == check))

    return select


def in_check(context):
    return context.board.is_check()


def has_heavy_piece(context):
    board = context.board
    return bool((board.rooks | board.queens) & board.occupied_co[board.turn])


def can_fork_queen(context):
    board = context.board
    return bool(board.knights & board.occupied_co[board.turn] and
                board.queens & board.occupied_co[not board.turn])


def double_pawn_advances(context):
    distance = 16 if context.board.turn else -16
    return {move.to_square: move for move in context.moves_by_piece.get(chess.PAWN, ())
            if move.to_square - move.from_square == distance}


def knight_bishop_retreat_lines(context):
    board = context.board
    color = board.turn
    bishops = board.pieces_mask(chess.BISHOP, not color)
    edge_pawns = board.pieces_mask(chess.PAWN, not color) & (chess.BB_FILE_A | chess.BB_FILE_H)
    if not bishops or not edge_pawns:
        return
    for move in context.query(moves_by(chess.KNIGHT, capture=False)):
        covered = chess.BB_KNIGHT_ATTACKS[move.to_square]
        attacked_bishops = bishops & covered
        if not attacked_bishops:
            continue
        child = context.child(move)
        for retreat in child.generate_legal_moves(from_mask=attacked_bishops, to_mask=covered):
            if child.is_capture(retreat):
                continue
            after_retreat = play(child, retreat)
            take = chess.Move(move.to_square, retreat.to_square)
            if not after_retreat.is_legal(take):
                continue
            after_capture = play(after_retreat, take)
            for recapture in after_capture.generate_legal_captures(
                from_mask=edge_pawns, to_mask=chess.BB_SQUARES[take.to_square]
            ):
                yield move, retreat, take, recapture


def bishop_pins_knight_to_king(board, knight_color, bishop, knight):
    king = board.king(knight_color)
    knight_mask = chess.BB_SQUARES[knight]
    return (king is not None and bool(board.attacks_mask(bishop) & knight_mask)
            and chess.between(bishop, king) & board.occupied == knight_mask)


def queen_targets_pawn_in_front_of_corner_rook(board, queen, queen_color):
    enemy_home = chess.BB_RANK_7 if queen_color else chess.BB_RANK_2
    corner_rooks = board.pieces_mask(chess.ROOK, not queen_color) & chess.BB_CORNERS
    pawns = board.pieces_mask(chess.PAWN, not queen_color) & enemy_home
    for pawn in chess.scan_forward(board.attacks_mask(queen) & pawns & chess.BB_FILES[chess.square_file(queen)]):
        if corner_rooks & chess.BB_KING_ATTACKS[pawn]:
            yield pawn


def passed_pawns(board, color):
    """Pawns with no enemy pawn ahead on their file or either neighboring file."""
    enemy = board.pieces(chess.PAWN, not color)
    result = []
    for pawn in board.pieces(chess.PAWN, color):
        rank = chess.square_rank(pawn)
        if not any(abs(chess.square_file(other) - chess.square_file(pawn)) <= 1
                   and (chess.square_rank(other) > rank if color else chess.square_rank(other) < rank)
                   for other in enemy):
            result.append(pawn)
    return tuple(result)
