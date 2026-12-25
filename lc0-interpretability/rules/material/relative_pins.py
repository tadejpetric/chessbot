"""Attacking, exploiting and bypassing a relative pin to the queen."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


def bishop_pins(context, victim):
    board = context.board
    knights = board.pieces_mask(chess.KNIGHT, victim)
    pins = []
    for bishop in board.pieces(chess.BISHOP, not victim):
        for queen in board.pieces(chess.QUEEN, victim):
            blockers = chess.between(bishop, queen) & board.occupied
            if (chess.popcount(blockers) == 1 and blockers & knights
                    and board.attacks_mask(bishop) & blockers):
                pins.append((bishop, chess.lsb(blockers), queen))
    return tuple(pins)


@rule(moves=moves_by(chess.PAWN, capture=False))
def pawn_attacks_pinner(context, moves):
    us = context.board.turn
    for bishop, knight, queen in context.query(bishop_pins, us):
        for move in moves:
            if chess.BB_PAWN_ATTACKS[us][move.to_square] & chess.BB_SQUARES[bishop]:
                yield Explanation(move, "pawn_chases_bishop_pinning_knight_to_queen",
                                  ("A pawn challenges the bishop pinning a knight to the queen.",),
                                  bindings=(("bishop", bishop), ("knight", knight), ("queen", queen)))


@rule(moves=moves_by(chess.KNIGHT, target=chess.PAWN, to_mask=CENTER))
def knight_exploits_relative_pin(context, moves):
    us = context.board.turn
    for bishop, knight, queen in context.query(bishop_pins, not us):
        for move in moves:
            if context.board.attackers_mask(not us, move.to_square) & context.board.pawns:
                continue
            back = chess.Move(knight, move.to_square)
            if back not in context.captures_on_landing(move):
                continue
            after = play(context.child(move), back)
            take = chess.Move(bishop, queen)
            if after.is_legal(take):
                yield Explanation(move, "knight_takes_pawn_under_relative_pin",
                                  ("A knight takes a central pawn. A knight recapture exposes the queen to the bishop.",),
                                  lines=((move, back, take),))


@rule(moves=moves_by(chess.BISHOP, target=chess.PAWN, check=True))
def checking_clearance(context, moves):
    us = context.board.turn
    for bishop, knight, queen in context.query(bishop_pins, us):
        for move in moves:
            child = context.child(move)
            for reply in context.captures_on_landing(move):
                if child.piece_type_at(reply.from_square) != chess.KING:
                    continue
                after = play(child, reply)
                for take in after.generate_legal_captures(from_mask=chess.BB_SQUARES[queen],
                                                         to_mask=after.knights):
                    if not chess.between(queen, take.to_square) & chess.BB_SQUARES[move.from_square]:
                        continue
                    if not chess.BB_KNIGHT_ATTACKS[knight] & chess.BB_SQUARES[take.to_square]:
                        continue
                    yield Explanation(move, "checking_bishop_clears_queen_capture",
                                      ("The bishop checks to clear a queen capture of a knight.",
                                       "The alternative knight recapture would expose the queen to a bishop.",),
                                      bindings=(("pinner", bishop), ("pinned", knight)),
                                      lines=((move, reply, take),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_turns_knight_attack_into_pin(context, moves):
    board = context.board
    us = board.turn
    rooks = board.pieces_mask(chess.ROOK, not us)
    if not rooks:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        threats = board.attackers_mask(not us, start) & board.knights
        if not threats or context.captures_on_landing(move):
            continue
        child = context.child(move)
        for knight in chess.scan_forward(threats & child.attacks_mask(end)):
            for rook in chess.scan_forward(rooks):
                if chess.between(end, rook) & child.occupied != chess.BB_SQUARES[knight]:
                    continue
                yield Explanation(move, "queen_escapes_knight_and_pins_it_to_rook",
                                  ("The queen escapes the knight and attacks it along a line to a rook.",),
                                  bindings=(("knight", knight), ("rook", rook)), lines=((move,),))
