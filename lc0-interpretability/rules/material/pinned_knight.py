"""Reinforcing and exchanging a knight under a bishop pin."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule
from .relative_pins import bishop_pins


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_joins_bishop_pin(context, moves):
    board = context.board
    for bishop, knight, pinned_to in context.query(bishop_pins, not board.turn):
        for move in moves:
            if (not board.attacks_mask(move.from_square) & chess.BB_SQUARES[knight]
                    and context.child(move).attacks_mask(move.to_square) & chess.BB_SQUARES[knight]
                    and not context.captures_on_landing(move)):
                yield Explanation(move, "queen_attacks_knight_pinned_to_queen",
                                  ("The queen adds pressure to a knight pinned to the opposing queen by a bishop.",),
                                  bindings=(("bishop", bishop), ("knight", knight), ("queen", pinned_to)))


@rule(moves=moves_by(chess.ROOK, capture=False))
def rook_guards_doubly_attacked_knight(context, moves):
    board = context.board
    us = board.turn
    for bishop, knight, queen in context.query(bishop_pins, us):
        if not board.attackers_mask(not us, knight) & board.queens:
            continue
        for move in moves:
            if (not board.attacks_mask(move.from_square) & chess.BB_SQUARES[knight]
                    and context.child(move).attacks_mask(move.to_square) & chess.BB_SQUARES[knight]
                    and not context.captures_on_landing(move)):
                yield Explanation(move, "rook_guards_doubly_attacked_pinned_knight",
                                  ("A rook reinforces a pinned knight against a bishop and queen.",),
                                  bindings=(("knight", knight), ("queen", queen), ("bishop", bishop)))


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT))
def bishop_takes_with_queen_support(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(us, end) & board.queens:
            continue
        child = context.child(move)
        for reply in context.captures_on_landing(move):
            if child.piece_type_at(reply.from_square) != chess.QUEEN:
                continue
            after = play(child, reply)
            for take in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "bishop_takes_knight_inviting_queen_trade",
                                  ("The bishop captures a knight on a square where a queen recapture allows a queen trade.",),
                                  lines=((move, reply, take),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, target=chess.KNIGHT))
def bishop_develops_to_take_knight(context, moves):
    board = context.board
    for move in moves:
        if not context.captures_on_landing(move) and board.attackers_mask(board.turn, move.to_square) & board.knights:
            yield Explanation(move, "home_bishop_recovers_knight",
                              ("A bishop develops by taking a knight instead of using a defending knight.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, target=chess.BISHOP))
def queen_avoids_doubled_pawns(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        if board.pieces_mask(chess.PAWN, us) & file and board.attackers_mask(us, end) & board.pawns:
            yield Explanation(move, "queen_takes_bishop_instead_of_doubling_pawns",
                              ("A queen capture avoids immediately doubling pawns on the bishop's file.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishops_contest_diagonal(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        targets = context.child(move).attacks_mask(end) & board.pieces_mask(chess.BISHOP, not us)
        if not targets:
            continue
        if board.attackers_mask(us, end) & board.queens and board.attackers_mask(us, end) & board.pawns:
            yield Explanation(move, "bishop_challenges_bishop_with_two_recaptures",
                              ("The bishop challenges another bishop with both queen and pawn cover.",),
                              bindings=(("opponent", chess.lsb(targets)),))
        if (board.attackers_mask(not us, move.from_square) & targets
                and chess.popcount(board.attackers_mask(us, end) & board.pawns) >= 2):
            yield Explanation(move, "bishop_retreats_along_diagonal_to_two_pawns",
                              ("The bishop keeps contact with the attacking bishop under two pawns' protection.",),
                              bindings=(("opponent", chess.lsb(targets)),))


@rule(moves=moves_by(chess.QUEEN, target=chess.QUEEN))
def queen_exchange_doubles_pawns(context, moves):
    for move in moves:
        child = context.child(move)
        file = chess.BB_FILES[chess.square_file(move.to_square)]
        if not child.pieces_mask(chess.PAWN, child.turn) & file:
            continue
        replies = context.captures_on_landing(move)
        if replies and all(child.piece_type_at(reply.from_square) == chess.PAWN for reply in replies):
            yield Explanation(move, "queen_trade_doubles_pawns",
                              ("Every immediate recapture in the queen trade doubles opposing pawns.",),
                              lines=tuple((move, reply) for reply in replies))


@rule(moves=moves_by(chess.PAWN, target=chess.QUEEN))
def pawn_recovers_queen(context, moves):
    for move in moves:
        if not context.captures_on_landing(move):
            yield Explanation(move, "pawn_takes_loose_queen",
                              ("A pawn takes the queen without an immediate recapture.",), lines=((move,),))
