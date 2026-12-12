"""Checking the king onto a line shared with one of its own heavy pieces."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


def rook_skewers(board):
    """Prove that every evasion allows the checking rook to take its target."""
    us = board.turn
    king = board.king(not us)
    for target in chess.scan_forward((board.rooks | board.queens) & board.occupied_co[not us]):
        if chess.square_rank(king) != chess.square_rank(target) and chess.square_file(king) != chess.square_file(target):
            continue
        if chess.between(king, target) & board.occupied:
            continue
        for check in board.generate_legal_moves(from_mask=board.rooks):
            if not chess.between(check.to_square, target) & chess.BB_SQUARES[king]:
                continue
            checked = play(board, check)
            if not checked.checkers_mask() & chess.BB_SQUARES[check.to_square]:
                continue
            take = chess.Move(check.to_square, target)
            lines = []
            for reply in checked.legal_moves:
                if reply.from_square == target or not play(checked, reply).is_legal(take):
                    break
                lines.append((check, reply, take))
            else:
                if lines:
                    yield target, tuple(lines)


@rule(moves=moves_by(chess.BISHOP, check=True))
def bishop_check_draws_king_into_rook_skewer(context, moves):
    board = context.board
    if not (board.pieces_mask(chess.ROOK, board.turn)
            and board.occupied_co[not board.turn] & (board.rooks | board.queens)):
        return
    for move in moves:
        child = context.child(move)
        replies = tuple(child.legal_moves)
        if len(replies) != 1 or replies[0].from_square != child.king(child.turn):
            continue
        reply, = replies
        for target, lines in rook_skewers(play(child, reply)):
            yield Explanation(
                move, "bishop_check_draws_king_into_rook_skewer",
                ("The only evasion places the king in front of a heavy piece.",
                 "A rook check then leaves the piece open to capture after every reply."),
                bindings=(("king", reply.to_square), ("target", target)),
                lines=tuple((move, reply, *line) for line in lines),
            )


@rule(moves=moves_by(chess.KING, target=chess.PAWN))
def king_capture_allows_skewer(context, moves):
    board = context.board
    if not (board.pieces_mask(chess.ROOK, not board.turn)
            and board.occupied_co[board.turn] & (board.rooks | board.queens)):
        return
    for move in moves:
        for target, lines in rook_skewers(context.child(move)):
            yield Explanation(move, "king_takes_pawn_into_forced_rook_skewer",
                              ("The king capture allows a rook check that exposes a heavy piece after every reply.",),
                              bindings=(("target", target),), lines=tuple((move, *line) for line in lines))


@rule(moves=moves_by(chess.ROOK, check=True))
def rook_check_skewers_heavy_piece(context, moves):
    for target, lines in rook_skewers(context.board):
        yield Explanation(lines[0][0], "rook_check_skewers_heavy_piece_after_every_evasion",
                          ("Every evasion of the rook check exposes a heavy piece to capture by that rook.",),
                          bindings=(("target", target),), lines=lines)
