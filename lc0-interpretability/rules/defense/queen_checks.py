"""King routes that limit legal queen checks in queen endings."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, material_gain, play
from ..material.queen_passer import queen_ending
from ..queries import moves_by
from ..registry import rule


def safe_queen_checks(board):
    """Direct queen checks without a material loss on the checking square."""
    for check in board.generate_legal_moves(from_mask=board.queens):
        if not board.gives_check(check):
            continue
        child = play(board, check)
        if not child.checkers_mask() & chess.BB_SQUARES[check.to_square]:
            continue
        if exchange_on(child, check.to_square)[0] <= material_gain(board, check):
            yield check


@rule(when=queen_ending)
def limit_followup_checks(context):
    board = context.board
    moves = context.query(moves_by(chess.KING, capture=False, check=False))
    if len(moves) < 2:
        return
    checks = {move: tuple(safe_queen_checks(context.child(move))) for move in moves}
    least = min(map(len, checks.values()))
    alternatives = tuple((move, replies[0]) for move, replies in checks.items() if len(replies) > least)
    if not alternatives:
        return
    for move, replies in checks.items():
        if len(replies) != least:
            continue
        if not replies and board.is_check():
            yield Explanation(move, "king_escape_stops_safe_queen_checks",
                              ("After this escape every further direct queen check loses material"
                               " on the checking square, or no such check is legal.",
                               "Other king moves still allow a safe queen check."),
                              lines=((move,), *alternatives))
        elif least == 1 and not board.is_check() and len(alternatives) == len(moves) - 1:
            # A single check can still be decisive. Require a king
            # escape that cuts off the checking sequence.
            after = play(context.child(move), replies[0])
            escape = next((step for step in after.generate_legal_moves(from_mask=after.kings)
                           if not any(safe_queen_checks(play(after, step)))), None)
            if escape is None:
                continue
            yield Explanation(move, "king_restricts_queen_to_one_safe_check",
                              ("Only this king move limits the queen to one direct check without a local loss."
                               " The king can then escape all further safe queen checks.",),
                              lines=((move, replies[0], escape), *alternatives))
