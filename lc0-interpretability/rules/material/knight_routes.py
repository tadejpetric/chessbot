"""Reaching a pawn-supported outpost or a fork via an empty intermediate square."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, moves_by
from ..registry import rule


def double_pawn_posts(board, us):
    for square in chess.scan_forward(CENTER & ~board.occupied):
        if (not board.pawns & chess.BB_FILES[chess.square_file(square)]
                and chess.popcount(board.attackers_mask(us, square) & board.pawns) == 2
                and not board.attackers_mask(not us, square) & board.pawns):
            yield square


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def double_pawn_outpost(context, moves):
    board = context.board
    us = board.turn
    for post in double_pawn_posts(board, us):
        for move in moves:
            end = move.to_square
            if end == post:
                child = context.child(move)
                for take in context.captures_on_landing(move):
                    if board.piece_type_at(take.from_square) != chess.BISHOP:
                        continue
                    after = play(child, take)
                    lines = tuple((move, take, m) for m in after.generate_legal_captures(
                        from_mask=after.pawns, to_mask=chess.BB_SQUARES[end]))
                    if len(lines) == 2:
                        yield Explanation(move, "knight_takes_outpost_with_two_pawn_replies_to_bishop",
                                          ("Both pawns can replace the central knight if the bishop takes.",), lines=lines)
            elif (chess.BB_KNIGHT_ATTACKS[end] & chess.BB_SQUARES[post]
                  and board.attackers_mask(us, end) & board.pawns
                  and not context.captures_on_landing(move)):
                yield Explanation(move, "knight_heads_for_double_pawn_outpost_under_pawn_cover",
                                  ("A pawn covers the knight's route to a central post supported by two pawns.",),
                                  bindings=(("outpost", post), ("via", end)))


def fork_posts(board, us):
    """Empty posts from which a knight attacks a bishop and at least two pawns."""
    bishops = board.pieces_mask(chess.BISHOP, not us)
    pawns = board.pieces_mask(chess.PAWN, not us)
    if not bishops or chess.popcount(pawns) < 2:
        return
    for bishop in chess.scan_forward(bishops):
        for post in chess.scan_forward(chess.BB_KNIGHT_ATTACKS[bishop] & ~board.occupied):
            targets = chess.BB_KNIGHT_ATTACKS[post] & pawns
            if (chess.popcount(targets) >= 2 and not board.attackers_mask(not us, post) & board.pawns
                    and board.attackers_mask(us, post) & (board.queens | board.rooks)):
                yield post, bishop, targets


@rule(moves=moves_by(chess.KNIGHT, capture=False, to_mask=chess.BB_BACKRANKS))
def knight_routes_to_fork(context, moves):
    board = context.board
    us = board.turn
    for post, bishop, targets in fork_posts(board, us):
        for move in moves:
            end = move.to_square
            if not chess.BB_KNIGHT_ATTACKS[end] & chess.BB_SQUARES[post]:
                continue
            child = context.child(move)
            if child.is_check() or context.captures_on_landing(move):
                continue
            # This tests a potential route. The opponent need not allow it.
            step = chess.Move(end, post)
            ready = play(child, chess.Move.null())
            if not ready.is_legal(step) or exchange_on(play(ready, step), post)[0]:
                continue
            bindings = (("post", post), ("bishop", bishop),
                        *(("pawn", p) for p in chess.scan_forward(targets)))
            yield Explanation(move, "knight_routes_to_bishop_and_two_pawns",
                              ("After retreating to the back rank and a pass the knight can attack a bishop and two pawns without losing the knight on its post.",),
                              bindings=bindings, lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, capture=False, from_mask=chess.BB_FILE_D))
def knight_releases_rook_behind_outpost(context, moves):
    board = context.board
    us = board.turn
    outposts = board.pieces_mask(chess.KNIGHT, us) & CENTER & chess.BB_FILE_D
    for post in chess.scan_forward(outposts):
        for move in moves:
            end = move.to_square
            if (move.from_square == post or not chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.PAWN, not us) & CENTER
                    or context.captures_on_landing(move)):
                continue
            child = context.child(move)
            rooks = child.attackers_mask(us, post) & board.rooks & chess.BB_FILE_D
            if rooks and not board.attackers_mask(us, post) & rooks:
                yield Explanation(move, "knight_uncovers_rook_support_for_outpost_and_attacks_center",
                                  ("The knight attacks a central pawn while opening rook support for the other knight.",),
                                  bindings=(("outpost", post), ("rook", chess.lsb(rooks))))
