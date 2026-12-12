"""Bishop checks that guarantee a queen capture, including after a queen decoy."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import in_check, moves_by
from ..registry import rule


def queen_loss_branches(checked, bishop, queen):
    """For each evasion prove a legal capture of this queen. Include QxB lines."""
    branches = []
    for reply in checked.legal_moves:
        after = play(checked, reply)
        target = reply.to_square if reply.from_square == queen else queen
        origins = after.occupied_co[after.turn] if reply.to_square == bishop else chess.BB_SQUARES[bishop]
        take = next(after.generate_legal_captures(from_mask=origins, to_mask=chess.BB_SQUARES[target]), None)
        if not take:
            return ()
        branches.append((reply, take))
    return tuple(branches)


def bishop_skewers(board):
    us = board.turn
    king = board.king(not us)
    for queen in board.pieces(chess.QUEEN, not us):
        ray = chess.between(queen, king)
        if not ray or ray & board.occupied:
            continue
        for move in board.generate_legal_moves(from_mask=board.bishops, to_mask=ray):
            child = play(board, move)
            if (move.to_square not in child.checkers()
                    or not child.attacks_mask(move.to_square) & chess.BB_SQUARES[queen]):
                continue
            branches = queen_loss_branches(child, move.to_square, queen)
            if branches:
                yield move, queen, tuple((move, *line) for line in branches)


@rule()
def bishop_check_forces_queen_capture(context):
    for move, queen, lines in bishop_skewers(context.board):
        yield Explanation(move, "bishop_checks_between_king_and_queen_forcing_queen_loss",
                          ("The bishop checks between the king and queen. Every evasion leaves the queen capturable.",),
                          bindings=(("queen", queen), ("bishop", move.to_square)), lines=lines)


@rule(moves=moves_by(chess.QUEEN, capture=True))
def queen_capture_invites_bishop_skewer(context, moves):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.BISHOP, us):
        return
    for move in moves:
        for reply in context.captures_on_landing(move):
            if board.piece_type_at(reply.from_square) != chess.QUEEN:
                continue
            after = play(context.child(move), reply)
            for check, queen, lines in bishop_skewers(after):
                if reply.to_square == queen:
                    yield Explanation(move, "queen_capture_draws_queen_onto_forcing_bishop_skewer",
                                      ("If the other queen takes, a bishop skewer guarantees its capture.",),
                                      bindings=(("decoy", queen), ("skewer", check.to_square)),
                                      lines=tuple((move, reply, *line) for line in lines))


@rule(when=in_check)
def queen_takes_checking_skewer(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.QUEEN, target=chess.BISHOP)):
        queen, bishop = move.from_square, move.to_square
        if not (chess.BB_SQUARES[bishop] & board.checkers_mask()
                and board.attacks_mask(bishop) & chess.BB_SQUARES[queen]
                and chess.between(queen, board.king(us)) & chess.BB_SQUARES[bishop]):
            continue
        for reply, take in queen_loss_branches(board, bishop, queen):
            if reply == move:
                yield Explanation(move, "queen_takes_checking_bishop_before_forced_loss",
                                  ("Every evasion loses the queen. Taking the checking bishop recovers a piece.",),
                                  lines=((move, take),))


@rule(moves=moves_by(chess.KNIGHT, target=chess.QUEEN))
def knight_captures_unprotected_queen(context, moves):
    for move in moves:
        if not context.captures_on_landing(move):
            yield Explanation(move, "knight_takes_queen_without_recapture",
                              ("A knight can take the queen without an immediate recapture.",),
                              lines=((move,),))
