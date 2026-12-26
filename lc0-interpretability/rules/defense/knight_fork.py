"""Defending a king and rook against consecutive knight checks on one square."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


def fork_entries(board, color):
    """Vacant squares on which an opposing knight could fork king and rook."""
    king = board.king(color)
    for rook in board.pieces(chess.ROOK, color):
        entries = chess.BB_KNIGHT_ATTACKS[king] & chess.BB_KNIGHT_ATTACKS[rook] & ~board.occupied
        for square in chess.scan_forward(entries):
            yield rook, square


def covered_forks(child, guard, target):
    """Answer each checking jump, using the new guard for the last recapture."""
    lines = []
    mask = chess.BB_SQUARES[target]
    for jump in child.generate_legal_moves(from_mask=child.knights, to_mask=mask):
        checked = play(child, jump)
        if not checked.is_check():
            continue
        take = chess.Move(guard, target)
        for reply in checked.generate_legal_captures(to_mask=mask):
            after = play(checked, reply)
            second = tuple(after.generate_legal_captures(from_mask=after.knights, to_mask=mask))
            if second:
                if all(play(after, again).is_legal(take) for again in second):
                    lines.extend((jump, reply, again, take) for again in second)
                    break
            elif reply == take:
                lines.append((jump, take))
                break
        else:
            return ()
    return tuple(lines)


@rule()
def minor_piece_covers_fork(context):
    board = context.board
    us = board.turn
    if board.queens or not board.pieces_mask(chess.KNIGHT, not us):
        return
    for rook, target in fork_entries(board, us):
        if not board.attackers_mask(not us, target) & board.knights:
            continue
        # A pawn that already answers every checking jump makes an
        # additional guard redundant. Reuse the legal sequence check so
        # pins and a second attacking knight still matter.
        pawns = board.attackers_mask(us, target) & board.pawns
        if pawns and not board.is_check():
            passed = play(board, chess.Move.null())
            if any(covered_forks(passed, pawn, target) for pawn in chess.scan_forward(pawns)):
                continue
        for piece in (chess.KNIGHT, chess.BISHOP):
            for move in context.query(moves_by(piece, capture=False)):
                if board.attacks_mask(move.from_square) & chess.BB_SQUARES[target]:
                    continue
                child = context.child(move)
                if (not child.attacks_mask(move.to_square) & chess.BB_SQUARES[target]
                        or context.captures_on_landing(move)):
                    continue
                lines = covered_forks(child, move.to_square, target)
                if lines:
                    yield Explanation(move, "minor_piece_covers_king_rook_fork_including_second_knight",
                                      ("A minor piece covers the fork square. It can take the checking knight,"
                                       " or the next knight if both jump in succession.",),
                                      bindings=(("rook", rook), ("fork", target)),
                                      lines=tuple((move, *line) for line in lines))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def second_knight_pressure(context, moves):
    board = context.board
    us = board.turn
    if board.queens or chess.popcount(board.pieces_mask(chess.KNIGHT, us)) < 2:
        return
    for rook, target in fork_entries(board, not us):
        current = board.attackers_mask(us, target) & board.knights
        if not current:
            continue
        for move in moves:
            attacks = chess.BB_KNIGHT_ATTACKS[move.to_square]
            if (attacks & chess.BB_SQUARES[target] and attacks & board.pieces_mask(chess.BISHOP, not us)
                    and current & ~chess.BB_SQUARES[move.from_square] and not context.captures_on_landing(move)):
                yield Explanation(move, "knight_chases_bishop_and_joins_king_rook_fork_threat",
                                  ("A second knight aims at the fork square while attacking a bishop.",),
                                  bindings=(("rook", rook), ("fork", target)), lines=((move,),))


@rule(moves=moves_by(chess.KING))
def king_allows_knight_fork(context, moves):
    board = context.board
    us = board.turn
    if not (board.pieces_mask(chess.KNIGHT, not us) and board.pieces_mask(chess.ROOK, us)):
        return
    for move in moves:
        child = context.child(move)
        for rook, square in fork_entries(child, us):
            for fork in child.generate_legal_moves(from_mask=child.knights, to_mask=chess.BB_SQUARES[square]):
                after = play(child, fork)
                if after.is_check() and not any(after.generate_legal_captures(to_mask=chess.BB_SQUARES[square])):
                    yield Explanation(move, "king_allows_unanswered_knight_fork_of_rook",
                                      ("A knight can check and attack a rook without being taken immediately.",),
                                      lines=((move, fork),), bindings=(("rook", rook),))
