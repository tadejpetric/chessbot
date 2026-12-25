"""Both queens on the board, racing to support or contain a passed pawn."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by, passed_pawns
from ..registry import rule


def queen_ending(context):
    board = context.board
    return not board.rooks and all(board.pieces_mask(chess.QUEEN, color) for color in chess.COLORS)


@rule(when=queen_ending)
def advance_passer_under_queen_cover(context):
    board = context.board
    us = board.turn
    passers = passed_pawns(board, us)
    for move in context.query(moves_by(chess.PAWN, capture=False)):
        end = move.to_square
        if move.from_square not in passers or move.promotion:
            continue
        if (chess.square_rank(end) if us else 7 - chess.square_rank(end)) < 4:
            continue
        child = context.child(move)
        if exchange_on(child, end)[0]:
            continue
        if child.attackers_mask(us, end) & board.queens:
            yield Explanation(move, "advance_passer_with_queen_cover",
                              ("A passed pawn enters enemy territory with queen support.",), lines=((move,),))
        if chess.square_rank(end) == (5 if us else 2):
            for queen in chess.scan_forward(board.attackers_mask(us, move.from_square) & board.queens):
                opened = child.attacks_mask(queen) & ~board.attacks_mask(queen)
                lines = []
                for step in child.generate_legal_moves(from_mask=child.kings):
                    ready = play(child, step)
                    for check in ready.generate_legal_moves(from_mask=chess.BB_SQUARES[queen], to_mask=opened):
                        if ready.gives_check(check) and not exchange_on(play(ready, check), check.to_square)[0]:
                            lines.append((move, step, check))
                if lines:
                    yield Explanation(move, "passer_clears_queen_checks_on_sixth_rank_advance",
                                      ("Advancing the passed pawn to the sixth rank frees a queen line."
                                       " The queen can use it to check after a king move.",),
                                      bindings=(("queen", queen),), lines=tuple(lines))
        if not child.is_check():
            again = play(child, chess.Move.null())
            push = chess.Move(end, end + (8 if us else -8))
            if again.is_legal(push) and not exchange_on(play(again, push), push.to_square)[0]:
                yield Explanation(move, "advanced_passer_can_continue_safely",
                                  ("If ignored, the passed pawn can advance again without losing the exchange"
                                   " on either square.",), lines=((move,),))


def queen_exchange_on_passer(board, stop):
    """The queen takes the passer. If queens trade, the king can recapture."""
    target = chess.BB_SQUARES[stop]
    for take in board.generate_legal_captures(from_mask=board.queens, to_mask=target):
        after = play(board, take)
        for reply in after.generate_legal_captures(from_mask=after.queens, to_mask=target):
            last = play(after, reply)
            for back in last.generate_legal_captures(from_mask=last.kings, to_mask=target):
                yield take, reply, back


@rule(when=queen_ending)
def king_approaches_queen_exchange(context):
    board = context.board
    us = board.turn
    for pawn in passed_pawns(board, not us):
        if chess.square_rank(pawn) != (2 if us else 5):
            continue
        stop = pawn + (-8 if us else 8)
        push = chess.Move(pawn, stop)
        if board.piece_at(stop) or not board.attackers_mask(us, stop) & board.queens:
            continue
        for move in context.query(moves_by(chess.KING, capture=False)):
            # One further king step must be enough to reach the square
            # covering a queen exchange on the penultimate rank.
            if (chess.square_distance(move.to_square, stop) != 2
                    or chess.square_distance(move.from_square, stop) <= 2):
                continue
            child = context.child(move)
            for check in child.generate_legal_moves(from_mask=child.queens, to_mask=~child.occupied):
                checked = play(child, check)
                if (not checked.is_check() or not checked.attacks_mask(check.to_square) & chess.BB_SQUARES[stop]):
                    continue
                for step in checked.generate_legal_moves(from_mask=checked.kings, to_mask=chess.BB_KING_ATTACKS[stop]):
                    ready = play(checked, step)
                    if not ready.is_legal(push) or not ready.gives_check(push):
                        continue
                    for exchange in queen_exchange_on_passer(play(ready, push), stop):
                        yield Explanation(move, "king_approaches_queen_exchange_on_checking_passer",
                                          ("After a queen check supporting the pawn advance, the king can step"
                                           " close enough to recapture if the pawn checks and the queens trade.",),
                                          bindings=(("pawn", pawn), ("stop", stop)),
                                          lines=((move, check, step, push, *exchange),))
