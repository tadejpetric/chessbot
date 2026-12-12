"""Knight attacks on connected pawns and their exchanges on an open file."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


def rook_recapture_lines(board, square):
    """Match every capture on the fork square with a legal rook recapture.

    One rook can cover a minor piece exchange, two can meet the additional
    exchange of rooks. Reject a pawn capture or an unanswerable last capture.
    """
    target = chess.BB_SQUARES[square]
    lines = []
    for take in board.generate_legal_captures(to_mask=target):
        if board.piece_type_at(take.from_square) not in (chess.BISHOP, chess.KNIGHT, chess.ROOK):
            return None
        after = play(board, take)
        for back in after.generate_legal_captures(from_mask=after.rooks, to_mask=target):
            tails = rook_recapture_lines(play(after, back), square)
            if tails is not None:
                lines.extend((take, back, *line) for line in tails)
                break
        else:
            return None
    return tuple(lines) or ((),)


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_forks_pawn_chain(context, moves):
    board = context.board
    us = board.turn
    enemy = board.pieces_mask(chess.PAWN, not us)
    for move in moves:
        # Keep routine development against a protected center separate
        # from a knight exploiting a chain after development.
        if chess.BB_SQUARES[move.from_square] & chess.BB_BACKRANKS:
            continue
        end = move.to_square
        pawns = chess.BB_KNIGHT_ATTACKS[end] & enemy
        if chess.popcount(pawns) < 2 or not pawns & CENTER:
            continue
        for pawn in chess.scan_forward(pawns):
            front = chess.BB_PAWN_ATTACKS[not us][pawn] & pawns
            if not front:
                continue
            lines = rook_recapture_lines(context.child(move), end)
            if lines:
                yield Explanation(move, "knight_attacks_both_ends_of_pawn_chain_with_recaptures",
                                  ("The knight attacks both pawns in a central chain.",
                                   "Any captures on the entry square can be answered by rooks."),
                                  bindings=(("base", pawn), ("front", chess.lsb(front))),
                                  lines=tuple((move, *line) for line in lines))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_escapes_bishop_with_fork(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        bishops = board.attackers_mask(not us, move.from_square) & board.bishops
        targets = chess.BB_KNIGHT_ATTACKS[move.to_square]
        if (targets & bishops and targets & board.pieces_mask(chess.PAWN, not us)
                and not context.captures_on_landing(move)):
            yield Explanation(move, "knight_evades_bishop_with_fork_of_bishop_and_pawn",
                              ("The knight escapes a bishop and attacks it along with a pawn.",),
                              bindings=(("bishop", chess.lsb(targets & bishops)),), lines=((move,),))
