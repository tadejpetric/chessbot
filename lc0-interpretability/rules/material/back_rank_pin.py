"""Reinforcing and renewing a pin along the king's back rank."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by
from ..registry import rule


def back_rank(board, color):
    rank = chess.BB_RANK_1 if color else chess.BB_RANK_8
    return rank if rank & board.pieces_mask(chess.KING, color) else 0


def pinning_entries(board, rooks):
    """Put the rook between the two queens. Check the exchange on its arrival."""
    us = board.turn
    rank = back_rank(board, not us)
    for queen in chess.scan_forward(rank & board.pieces_mask(chess.QUEEN, not us)):
        if not board.is_pinned(not us, queen):
            continue
        for guard in chess.scan_forward(board.attackers_mask(us, queen) & board.queens & rank):
            for entry in board.generate_legal_moves(from_mask=rooks, to_mask=chess.between(guard, queen)):
                child = play(board, entry)
                take = chess.Move(queen, entry.to_square)
                if not child.is_legal(take):
                    continue
                after = play(child, take)
                back = chess.Move(guard, entry.to_square)
                if after.is_legal(back) and after.gives_check(back) and not exchange_on(play(after, back), back.to_square)[0]:
                    yield entry, take, back


@rule(moves=moves_by(chess.ROOK, to_mask=chess.BB_BACKRANKS, capture=False))
def attack_pinned_queen(context, moves):
    board = context.board
    for line in pinning_entries(board, board.rooks):
        yield Explanation(line[0], "rook_joins_queen_against_pinned_back_rank_queen",
                          ("The rook steps in front of its queen to attack the pinned queen."
                           " Taking the rook allows a safe queen recapture with check.",), lines=(line,))


@rule(moves=moves_by(chess.ROOK, to_mask=chess.BB_BACKRANKS, capture=True, check=True))
def draw_queen_into_pin(context, moves):
    board = context.board
    if board.pieces_mask(chess.ROOK, board.turn).bit_count() < 2:
        return
    for move in moves:
        child = context.child(move)
        replies = tuple(child.legal_moves)
        if len(replies) != 1 or replies[0].to_square != move.to_square:
            continue
        take = replies[0]
        if child.piece_type_at(take.from_square) != chess.QUEEN:
            continue
        after = play(child, take)
        for line in pinning_entries(after, after.rooks):
            yield Explanation(move, "rook_check_draws_queen_onto_pin_for_second_rook",
                              ("Only the queen can take the checking rook."
                               " The other rook can then join its queen against the pinned queen.",),
                              lines=((move, take, *line),))


def recaptures_on_pin(child, rook, target):
    """Trace a rook capture, including an intervening queen trade if necessary."""
    square = chess.BB_SQUARES[target]
    for take in child.generate_legal_captures(from_mask=child.rooks, to_mask=square):
        after = play(child, take)
        back = chess.Move(rook, target)
        if after.is_legal(back):
            yield take, back
        for trade in after.generate_legal_captures(from_mask=after.queens, to_mask=square):
            traded = play(after, trade)
            for reply in traded.generate_legal_captures(from_mask=traded.queens, to_mask=square):
                if play(traded, reply).is_legal(back):
                    yield take, trade, reply, back


@rule(moves=moves_by(chess.ROOK, capture=False))
def cover_back_rank_from_side(context, moves):
    board = context.board
    us = board.turn
    rank = back_rank(board, us)
    for target in chess.scan_forward(rank & board.occupied_co[us] & (board.queens | board.knights)):
        if not (board.is_pinned(us, target) and board.attackers_mask(not us, target) & board.rooks & rank):
            continue
        file = chess.BB_FILES[chess.square_file(target)]
        for move in moves:
            end = move.to_square
            if not (chess.BB_SQUARES[end] & file) or chess.BB_SQUARES[move.from_square] & file:
                continue
            child = context.child(move)
            if exchange_on(child, end)[0]:
                continue
            for line in recaptures_on_pin(child, end, target):
                yield Explanation(move, "rook_covers_pinned_piece_through_back_rank_exchange",
                                  ("A rook switches files so it can recapture on the pinned square,"
                                   " even if the queens exchange there first.",), lines=((move, *line),))
