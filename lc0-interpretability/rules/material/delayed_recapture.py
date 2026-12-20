"""Deflect a guard and trade the other knight before recovering a pawn."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, moves_by
from ..registry import rule


def deflection_lines(child, guards, recapture):
    us = not child.turn
    target = chess.BB_SQUARES[recapture.to_square]
    for retreat in child.generate_legal_moves(from_mask=guards):
        if child.is_capture(retreat) or chess.BB_KNIGHT_ATTACKS[retreat.to_square] & target:
            continue
        after = play(child, retreat)
        if exchange_on(after, retreat.to_square)[0]:
            continue
        others = after.pieces_mask(chess.KNIGHT, not us) & ~chess.BB_SQUARES[retreat.to_square]
        for trade in after.generate_legal_captures(from_mask=after.bishops, to_mask=others):
            if exchange_on(child, trade.from_square)[0]:
                continue  # The opponent could win the trading bishop instead of retreating.
            taken = play(after, trade)
            for back in taken.generate_legal_captures(from_mask=taken.pawns, to_mask=chess.BB_SQUARES[trade.to_square]):
                ready = play(taken, back)
                if ready.is_legal(recapture) and not exchange_on(play(ready, recapture), recapture.to_square)[0]:
                    yield retreat, trade, back, recapture


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN, to_mask=CENTER))
def deflect_knight_before_recovering_pawn(context, captures):
    board = context.board
    us = board.turn
    for capture in captures:
        guards = board.attackers_mask(not us, capture.to_square)
        if not (guards & board.knights and guards & board.queens):
            continue
        for move in context.query(moves_by(chess.PAWN, capture=False)):
            chased = chess.BB_PAWN_ATTACKS[us][move.to_square] & guards & board.knights
            if not chased or exchange_on(context.child(move), move.to_square)[0]:
                continue
            lines = tuple((move, *line) for line in deflection_lines(context.child(move), chased, capture))
            if lines:
                yield Explanation(move, "chase_guard_and_trade_other_knight_before_pawn_recovery",
                                  ("A pawn chases a knight guarding the central pawn alongside the queen."
                                   " After a retreat the bishop can trade for the other knight,"
                                   " leaving a safe pawn capture in the center.",),
                                  bindings=(("pawn", capture.to_square), ("guard", chess.lsb(chased))), lines=lines)
