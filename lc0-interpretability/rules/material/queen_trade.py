"""Checking queen exchanges before a second capture."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, material_gain, play
from ..queries import moves_by
from ..registry import rule
from .exchange_balance import losing_exchanges


@rule(moves=moves_by(chess.QUEEN, target=chess.QUEEN, check=True))
def trade_before_winning_piece(context, moves):
    board = context.board
    us = board.turn
    targets = board.occupied_co[not us] & ~(board.queens | board.pawns)
    for move in moves:
        replies = context.captures_on_landing(move)
        if len(replies) != 1 or board.piece_type_at(replies[0].from_square) != chess.KING:
            continue
        back = replies[0]
        traded = play(context.child(move), back)
        for take in traded.generate_legal_captures(to_mask=targets):
            if not board.is_legal(take):
                continue
            gain = material_gain(traded, take)
            after = play(traded, take)
            profit = gain - exchange_on(after, take.to_square)[0]
            before, _ = exchange_on(board, take.to_square)
            if before <= 0 or profit < before:
                continue
            others = after.occupied_co[us] & ~(after.kings | chess.BB_SQUARES[take.to_square])
            if any(cost >= gain for _, (cost, _) in losing_exchanges(after, others)):
                continue
            yield Explanation(move, "checking_queen_trade_preserves_piece_win",
                              ("After the king takes back, the same piece can still be won."
                               " The exchange on its square is at least as favorable without queens.",),
                              lines=((move, back, take), (take,)))
