"""Checking clearances that also decoy a pawn defender."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, target=chess.PAWN, check=True))
def knight_clears_queen_ray_and_draws_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        child = context.child(move)
        for reply in context.captures_on_landing(move):
            if child.piece_type_at(reply.from_square) != chess.PAWN:
                continue
            after = play(child, reply)
            defended = board.attacks_mask(reply.from_square) & board.pieces_mask(chess.KNIGHT, not us)
            for take in after.generate_legal_captures(from_mask=after.queens, to_mask=defended):
                if not chess.between(take.from_square, take.to_square) & chess.BB_SQUARES[move.from_square]:
                    continue
                final = play(after, take)
                if any(final.generate_legal_captures(to_mask=chess.BB_SQUARES[take.to_square])):
                    continue
                yield Explanation(move, "knight_check_clears_queen_ray_and_decoys_defender",
                                  ("A checking capture clears the queen's line to an opposing knight.",
                                   "A pawn recapture abandons that knight, letting the queen take it safely."),
                                  bindings=(("defender", reply.from_square), ("target", take.to_square)),
                                  lines=((move, reply, take),))


@rule(moves=moves_by(chess.PAWN, capture=False))
def pawn_avoids_checking_clearance(context, moves):
    board = context.board
    us = board.turn
    own_knights = board.pieces_mask(chess.KNIGHT, us)
    for move in moves:
        start, end = move.from_square, move.to_square
        if not chess.BB_KNIGHT_ATTACKS[start] & chess.BB_SQUARES[board.king(us)]:
            continue
        guards = board.attackers_mask(us, end) & own_knights
        if not guards:
            continue
        for knight in chess.scan_forward(board.attackers_mask(not us, start) & board.knights):
            for queen in board.pieces(chess.QUEEN, not us):
                for target in chess.scan_forward(guards):
                    if chess.between(queen, target) & board.occupied == chess.BB_SQUARES[knight]:
                        yield Explanation(move, "pawn_evades_knight_clearance_under_knight_cover",
                                          ("The pawn leaves a knight attack for a square guarded by the knight behind the screen.",),
                                          bindings=(("screen", knight), ("queen", queen), ("target", target)))
