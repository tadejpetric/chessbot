"""Attacking a queen near the king and organizing pressure on the adjacent file."""

import chess

from ..core import Explanation
from ..queries import moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_attacks_queen_beside_king(context, moves):
    board = context.board
    us = board.turn
    near = chess.BB_KING_ATTACKS[board.king(not us)] & board.pieces_mask(chess.QUEEN, not us)
    for move in moves:
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & near
        if (targets and chess.square_distance(end, board.king(not us)) == 2
                and not context.captures_on_landing(move)):
            yield Explanation(move, "knight_attacks_queen_beside_king",
                              ("A knight approaches the king with tempo on the adjacent queen.",),
                              bindings=(("queen", chess.lsb(targets)),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_escapes_knight_close_to_king(context, moves):
    board = context.board
    us = board.turn
    king = board.king(us)
    for move in moves:
        start, end = move.from_square, move.to_square
        if (board.attackers_mask(not us, start) & board.knights
                and chess.square_distance(end, king) == 1
                and chess.square_file(start) == chess.square_file(end)
                and not context.captures_on_landing(move)):
            yield Explanation(move, "queen_evades_knight_staying_by_king",
                              ("The queen escapes a knight on the same file while staying beside the king.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.PAWN, capture=False))
def pawn_chases_knight_near_king(context, moves):
    board = context.board
    us = board.turn
    king = board.king(us)
    for move in moves:
        end = move.to_square
        if chess.square_distance(end, king) != 1:
            continue
        for knight in chess.scan_forward(chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.KNIGHT, not us)):
            if chess.BB_KNIGHT_ATTACKS[knight] & chess.BB_KING_ATTACKS[king]:
                yield Explanation(move, "shelter_pawn_chases_attacking_knight",
                                  ("A pawn beside the king drives at a knight controlling a flight square.",),
                                  bindings=(("knight", knight),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_aligns_with_knight_pressure(context, moves):
    board = context.board
    us = board.turn
    king = board.king(not us)
    for move in moves:
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        if (board.pawns & file or context.captures_on_landing(move)
                or chess.square_rank(move.from_square) != chess.square_rank(end)):
            continue
        attacked = context.child(move).attacks_mask(end) & file & chess.BB_KING_ATTACKS[king]
        for target in chess.scan_forward(attacked):
            if board.attackers_mask(us, target) & board.knights:
                yield Explanation(move, "queen_aligns_with_knight_on_open_file",
                                  ("The queen shifts to an open file and joins a knight in controlling a king flight.",),
                                  bindings=(("flight", target),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def rook_backs_queen_attack(context, moves):
    board = context.board
    us = board.turn
    king = board.king(not us)
    for move in moves:
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        child = context.child(move)
        queens = child.attacks_mask(end) & file & board.pieces_mask(chess.QUEEN, us)
        for queen in chess.scan_forward(queens):
            flights = child.attacks_mask(queen) & file & chess.BB_KING_ATTACKS[king]
            if (not file & board.pawns and not context.captures_on_landing(move)
                    and any(chess.between(end, square) & chess.BB_SQUARES[queen] for square in chess.scan_forward(flights))):
                yield Explanation(move, "rook_backs_queen_beside_enemy_king",
                                  ("The rook backs a queen controlling a flight along an open file.",),
                                  bindings=(("queen", queen),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_pressures_shelter_and_knight_target(context, moves):
    board = context.board
    us = board.turn
    pawns = board.pieces_mask(chess.PAWN, not us)
    shield = chess.BB_KING_ATTACKS[board.king(not us)] & pawns
    if not shield or not board.pieces_mask(chess.KNIGHT, us):
        return
    for move in moves:
        end = move.to_square
        child = context.child(move)
        pressure = child.attacks_mask(end) & pawns & ~board.attacks_mask(move.from_square)
        if not (pressure & shield and pressure & ~shield) or context.captures_on_landing(move):
            continue
        for other in chess.scan_forward(pressure & ~shield):
            guards = child.attackers_mask(us, other) & child.knights
            if guards:
                yield Explanation(move, "queen_attacks_shelter_and_knight_target",
                                  ("The queen attacks a pawn beside the king and a second pawn"
                                   " already in reach of a friendly knight.",),
                                  bindings=(("shelter", chess.lsb(pressure & shield)),
                                            ("target", other), ("knight", chess.lsb(guards))))
