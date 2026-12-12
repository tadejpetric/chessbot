"""Checking bishops supported by a queen or a knight and the resulting exchanges."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import in_check, moves_by
from ..registry import rule


def rook_takes_bishop_with_queen_check_back(board, target):
    for take in board.generate_legal_captures(from_mask=board.rooks, to_mask=chess.BB_SQUARES[target]):
        after = play(board, take)
        for back in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[target]):
            if after.gives_check(back):
                yield take, back


@rule(moves=moves_by(chess.BISHOP, check=True))
def check_under_queen_or_knight_cover(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        child = context.child(move)
        if not child.checkers_mask() & chess.BB_SQUARES[end]:
            continue
        for take, back in rook_takes_bishop_with_queen_check_back(child, end):
            if chess.between(back.from_square, end) & chess.BB_SQUARES[move.from_square]:
                yield Explanation(move, "bishop_checks_along_queen_ray_with_checking_recapture",
                                  ("The bishop checks along the queen's diagonal."
                                   " A rook capture allows the queen to take back with check.",),
                                  lines=((move, take, back),))
        if (board.piece_type_at(end) != chess.PAWN
                or not chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.ROOK, not us)):
            continue
        for take in context.captures_on_landing(move):
            if child.piece_type_at(take.from_square) != chess.BISHOP:
                continue
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=after.knights, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "bishop_takes_pawn_with_check_allowing_knight_tempo_on_rook",
                                  ("The bishop takes a pawn with check. A bishop exchange brings a knight"
                                   " to the same square with an attack on a rook.",),
                                  lines=((move, take, back),))


def royal_fork_after_escape(board):
    """The checking knight attacks both heavy pieces and can take the queen after every reply."""
    enemy = board.occupied_co[not board.turn]
    for fork in board.generate_legal_moves(from_mask=board.knights):
        targets = chess.BB_KNIGHT_ATTACKS[fork.to_square] & enemy
        if not (targets & board.kings and targets & board.queens and targets & board.rooks):
            continue
        child = play(board, fork)
        lines = []
        for escape in child.legal_moves:
            after = play(child, escape)
            back = next(after.generate_legal_captures(from_mask=chess.BB_SQUARES[fork.to_square],
                                                      to_mask=after.queens), None)
            if not back:
                break
            lines.append((fork, escape, back))
        else:
            if lines:
                return tuple(lines)
    return ()


@rule(when=in_check)
def evade_queen_backed_bishop(context):
    board = context.board
    checkers = board.checkers_mask() & board.bishops
    if not checkers or not (board.rooks and board.queens and board.knights):
        return
    exchanges = tuple(rook_takes_bishop_with_queen_check_back(board, chess.lsb(checkers)))
    if not exchanges:
        return
    forks, escapes = [], []
    for move in context.query(moves_by(chess.KING)):
        lines = royal_fork_after_escape(context.child(move))
        if lines:
            forks.extend((move, *line) for line in lines)
        else:
            escapes.append(move)
    if forks and len(escapes) == 1:
        yield Explanation(escapes[0], "king_evades_bishop_check_avoiding_fork_and_rook_exchange",
                          ("Taking the bishop with the rook permits a queen recapture with check."
                           " The other king escapes allow a knight fork of king, queen and rook.",),
                          lines=((escapes[0],), *exchanges, *forks))


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT))
def take_forking_knight(context, moves):
    board = context.board
    for move in moves:
        targets = chess.BB_KNIGHT_ATTACKS[move.to_square] & board.occupied_co[board.turn]
        if targets & board.bishops and targets & board.rooks:
            yield Explanation(move, "bishop_takes_knight_forking_bishop_and_rook",
                              ("The bishop removes a knight that attacks both a bishop and a rook.",),
                              lines=((move,),))
        if targets & board.queens:
            for reply in context.captures_on_landing(move):
                if board.piece_type_at(reply.from_square) == chess.PAWN:
                    yield Explanation(move, "bishop_takes_knight_attacking_queen_despite_pawn_recapture",
                                      ("The bishop trades for the attacking knight so the queen need not retreat.",),
                                      lines=((move, reply),))
