"""Short reversible cycles visible in the history planes."""

from .core import Explanation
from .registry import rule


@rule()
def resumes_recent_cycle(context):
    board = context.board
    if len(board.move_stack) < 4 or board.halfmove_clock < 4 or not board.is_repetition(2):
        return
    # Only use cycles whose starting position is still in the eight snapshots.
    for length in (4, 6):
        if len(board.move_stack) < length:
            continue
        move = board.move_stack[-length]
        if move not in context.legal_moves:
            continue
        earlier = board.copy(stack=length)
        for _ in range(length):
            earlier.pop()
        if (earlier.board_fen() == board.board_fen() and earlier.turn == board.turn
                and earlier.castling_rights == board.castling_rights
                and earlier.has_legal_en_passant() == board.has_legal_en_passant()):
            yield Explanation(move, "resumes_recent_cycle",
                              ("The position has returned and the same move starts the recent cycle again.",),
                              lines=(tuple(board.move_stack[-length:]),))
            return
