"""Driving off a knight before a central capture with tempo on the queen."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


def knight_capture_with_queen_tempo(board, pawn):
    for take in board.generate_legal_captures(from_mask=board.knights, to_mask=chess.BB_SQUARES[pawn]):
        queens = chess.BB_KNIGHT_ATTACKS[pawn] & board.pieces_mask(chess.QUEEN, not board.turn)
        if queens and not any(play(board, take).generate_legal_captures(to_mask=chess.BB_SQUARES[pawn])):
            return take


@rule(moves=moves_by(chess.PAWN, capture=False))
def pawn_chases_knight_guarding_center(context, moves):
    board = context.board
    us = board.turn
    enemy = board.occupied_co[not us]
    pawns = board.pawns & CENTER & enemy
    if not (pawns and board.knights & enemy and board.queens & enemy):
        return
    for move in moves:
        attacked = chess.BB_PAWN_ATTACKS[us][move.to_square] & board.knights & enemy
        for knight in chess.scan_forward(attacked):
            for pawn in chess.scan_forward(chess.BB_KNIGHT_ATTACKS[knight] & pawns):
                if not board.attackers_mask(us, pawn) & board.knights:
                    continue
                child = context.child(move)
                lines = []
                for reply in child.generate_legal_moves(from_mask=chess.BB_SQUARES[knight]):
                    after = play(child, reply)
                    if take := knight_capture_with_queen_tempo(after, pawn):
                        lines.append((move, reply, take))
                if lines:
                    yield Explanation(move, "pawn_chases_knight_guarding_central_capture_with_queen_tempo",
                                      ("Driving the knight away can leave a central pawn open to capture"
                                       " by a knight with tempo on the queen.",),
                                      bindings=(("knight", knight), ("pawn", pawn)), lines=tuple(lines))


@rule(moves=moves_by(chess.KNIGHT, to_mask=chess.BB_BACKRANKS, capture=False))
def retreat_behind_queen(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        if not board.attackers_mask(not us, start) & board.pawns or context.captures_on_landing(move):
            continue
        file = chess.BB_FILES[chess.square_file(end)]
        cover = board.attackers_mask(us, end)
        if (cover & board.kings and cover & board.queens & file
                and chess.BB_KNIGHT_ATTACKS[start] & board.pieces_mask(chess.PAWN, us) & CENTER):
            yield Explanation(move, "chased_knight_retreats_behind_queen_next_to_king",
                              ("The knight leaves the pawn attack for a square guarded by both king and queen.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.ROOK, target=chess.KNIGHT, to_mask=chess.BB_BACKRANKS))
def rook_takes_knight_preserving_queen_guard(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if context.captures_on_landing(move):
            continue
        for other in board.generate_legal_captures(from_mask=board.queens, to_mask=chess.BB_SQUARES[end]):
            guard = board.attacks_mask(other.from_square) & board.pieces_mask(chess.PAWN, us)
            lost = guard & ~context.child(other).attacks_mask(end)
            for pawn in chess.scan_forward(lost):
                if board.attackers_mask(not us, pawn) & board.bishops:
                    yield Explanation(move, "rook_takes_knight_preserving_queen_guard_of_attacked_pawn",
                                      ("The rook and queen can both take the knight."
                                       " Using the rook keeps the queen guarding a pawn attacked by a bishop.",),
                                      bindings=(("pawn", pawn),), lines=((move,), (other,)))
