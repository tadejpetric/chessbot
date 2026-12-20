"""Chasing a bishop and threatening a second knight jump against queen and rook."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, material_gain, play
from ..queries import moves_by
from ..registry import rule


def queen_rook_forks(board, knight):
    """Legal knight forks that the opponent cannot simply capture for a profit."""
    victims = board.occupied_co[not board.turn]
    if not (board.queens & victims and board.rooks & victims):
        return
    for jump in board.generate_legal_moves(from_mask=chess.BB_SQUARES[knight]):
        attacks = chess.BB_KNIGHT_ATTACKS[jump.to_square] & victims
        if not (attacks & board.queens and attacks & board.rooks):
            continue
        forked = play(board, jump)
        if exchange_on(forked, jump.to_square)[0] <= material_gain(board, jump):
            yield jump


@rule(moves=moves_by(chess.KNIGHT, target=chess.PAWN))
def knight_chases_bishop_with_fork(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.BISHOP, not us)
        child = context.child(move)
        if not targets or child.is_check() or exchange_on(child, end)[0]:
            continue
        ready = play(child, chess.Move.null())
        for jump in queen_rook_forks(ready, end):
            yield Explanation(move, "knight_wins_pawn_chasing_bishop_with_queen_rook_fork_in_reach",
                              ("The knight takes a pawn and attacks the bishop."
                               " If ignored, its next jump can fork the queen and rook.",),
                              bindings=(("bishop", chess.lsb(targets)), ("fork", jump.to_square)), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def evade_covering_fork(context, moves):
    board = context.board
    us = board.turn
    if board.is_check() or not board.pieces_mask(chess.QUEEN, us) or not board.pieces_mask(chess.ROOK, us):
        return
    ready = play(board, chess.Move.null())
    for knight in board.pieces(chess.KNIGHT, not us):
        attacked = chess.BB_KNIGHT_ATTACKS[knight] & board.pieces_mask(chess.BISHOP, us)
        if not attacked:
            continue
        for jump in queen_rook_forks(ready, knight):
            for move in moves:
                if not attacked & chess.BB_SQUARES[move.from_square] or context.captures_on_landing(move):
                    continue
                child = context.child(move)
                if not child.is_legal(jump):
                    continue
                forked = play(child, jump)
                take = chess.Move(move.to_square, jump.to_square)
                if forked.is_legal(take) and not exchange_on(play(forked, take), jump.to_square)[0]:
                    yield Explanation(move, "bishop_escapes_knight_and_can_take_it_on_queen_rook_fork",
                                      ("The attacked bishop retreats to a square where it can take the same knight"
                                       " if the knight forks the queen and rook.",),
                                      lines=((move, jump, take),))
