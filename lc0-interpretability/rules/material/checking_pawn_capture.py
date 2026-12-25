"""When a knight capture with check can start a bishop exchange."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by
from ..registry import rule


def exchange_lines(board, take):
    """Both bishops must be able to take on the knight's destination."""
    target = chess.BB_SQUARES[take.to_square]
    if not board.is_legal(take) or not board.gives_check(take):
        return
    child = play(board, take)
    if exchange_on(child, take.to_square)[0]:
        return
    for back in child.generate_legal_captures(from_mask=child.bishops, to_mask=target):
        after = play(child, back)
        for retake in after.generate_legal_captures(from_mask=after.bishops, to_mask=target):
            if not exchange_on(play(after, retake), take.to_square)[0]:
                yield take, back, retake


@rule(moves=moves_by(chess.KNIGHT, target=chess.PAWN, check=True))
def check_before_exchanging_bishops(context, moves):
    board = context.board
    for move in moves:
        lines = tuple(exchange_lines(board, move))
        if lines:
            yield Explanation(move, "knight_takes_pawn_with_check_and_bishop_recapture",
                              ("The knight takes a pawn with check. If a bishop takes the knight,"
                               " our bishop can finish the exchange.",), lines=lines)


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def prepare_checking_capture(context, moves):
    board = context.board
    us = board.turn
    check_posts = chess.BB_KNIGHT_ATTACKS[board.king(not us)] & board.pieces_mask(chess.PAWN, not us)
    for pawn in chess.scan_forward(check_posts):
        if not (board.attackers_mask(us, pawn) & board.bishops
                and board.attackers_mask(not us, pawn) & board.bishops):
            continue
        for move in moves:
            if not chess.BB_KNIGHT_ATTACKS[pawn] & chess.BB_SQUARES[move.to_square]:
                continue
            child = context.child(move)
            if child.is_check() or exchange_on(child, move.to_square)[0]:
                continue
            take = chess.Move(move.to_square, pawn)
            if not next(exchange_lines(play(child, chess.Move.null()), take), None):
                continue
            # If a rook can take a pawn in return, show the actual continuation.
            # The pass used to check the threat is never part of a witness.
            lines = tuple((move, reply, *line)
                          for reply in child.generate_legal_captures(from_mask=child.rooks, to_mask=child.pawns)
                          for line in exchange_lines(play(child, reply), take))
            yield Explanation(move, "knight_joins_bishop_threatening_pawn_capture_with_check",
                              ("The knight joins the bishop against a pawn. Taking the pawn with check"
                               " would allow a bishop recapture if the defending bishop takes.",),
                              bindings=(("pawn", pawn),), lines=lines or ((move,),))
