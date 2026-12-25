"""The edge pawn can interrupt or undermine a supporting pawn advance."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, capture=False))
def prevent_support(context, moves):
    board = context.board
    us = board.turn
    king = board.king(us)
    for move in moves:
        start, end = move.from_square, move.to_square
        if (chess.square_distance(king, start) != 1 or abs(end - start) != 16
                or context.captures_on_landing(move)):
            continue
        child = context.child(move)
        if child.is_attacked_by(not us, start):
            continue
        for push in child.generate_legal_moves(from_mask=child.pawns, to_mask=child.attacks_mask(end)):
            if child.is_capture(push) or abs(push.from_square - push.to_square) != 16:
                continue
            pushed = play(child, push)
            support = (pushed.attacks_mask(push.to_square) & board.pieces_mask(chess.PAWN, not us)
                       & ~EDGE_FILES)
            take = chess.Move(end, push.to_square)
            if not support or not pushed.is_legal(take) or exchange_on(play(pushed, take), take.to_square)[0]:
                continue
            yield Explanation(move, "edge_pawn_makes_flight_preventing_support_for_advanced_pawn",
                              ("The edge pawn makes space beside the king and can take the pawn"
                               " that would support an advanced enemy pawn.",),
                              bindings=(("advanced", chess.lsb(support)),), lines=((move, push, take),))
