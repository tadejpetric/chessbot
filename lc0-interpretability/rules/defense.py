"""Consequences of legal check evasions."""

import chess

from .core import Explanation, Strength
from .geometry import mating_checks


# Tested-by: test_reasoning.MechanicsTests.test_defender_must_interpose_when_king_escape_allows_mate
def only_safe_evasion(context):
    board = context.board
    if not board.is_check():
        return
    safe, refuted = [], []
    for move in board.legal_moves:
        mate = next(mating_checks(context.child(move)), None)
        if mate is None:
            safe.append(move)
        else:
            refuted.append((move, mate))
    for move, mate in refuted:
        yield Explanation(move, "allows_mate_after_evasion",
                          ("The opponent has an immediate mate.",), ((move, mate),))
    if len(safe) != 1 or not refuted:
        return
    move = safe[0]
    is_block = board.piece_type_at(move.from_square) != chess.KING and not board.is_capture(move)
    fact = "Interpose to answer the check." if is_block else "Answer the check with the unique safe evasion."
    yield Explanation(
        move, "avoid_mate_in_one",
        (fact, "Every other legal evasion gives the opponent an immediate mate."),
        tuple(refuted), Strength.ONLY_SAFE_EVASION,
    )
