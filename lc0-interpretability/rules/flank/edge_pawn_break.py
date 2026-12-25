"""The edge pawn can interrupt or undermine a supporting pawn advance."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, capture=False))
def prevent_support(context, moves):
    board = context.board
    us = board.turn
    king = board.king(us)
    for move in moves:
        start, end = move.from_square, move.to_square
        if (chess.square_distance(king, start) != 1 or abs(end - start) != 16
                or context.captures_on_landing(move)):
            continue
        child = context.child(move)
        if child.is_attacked_by(not us, start):
            continue
        for push in child.generate_legal_moves(from_mask=child.pawns, to_mask=child.attacks_mask(end)):
            if child.is_capture(push) or abs(push.from_square - push.to_square) != 16:
                continue
            pushed = play(child, push)
            support = (pushed.attacks_mask(push.to_square) & board.pieces_mask(chess.PAWN, not us)
                       & ~EDGE_FILES)
            take = chess.Move(end, push.to_square)
            if not support or not pushed.is_legal(take) or exchange_on(play(pushed, take), take.to_square)[0]:
                continue
            yield Explanation(move, "edge_pawn_makes_flight_preventing_support_for_advanced_pawn",
                              ("The edge pawn makes space beside the king and can take the pawn"
                               " that would support an advanced enemy pawn.",),
                              bindings=(("advanced", chess.lsb(support)),), lines=((move, push, take),))


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, capture=False))
def undermine_support(context, moves):
    board = context.board
    us = board.turn
    if board.queens or not board.pieces_mask(chess.KNIGHT, us):
        return
    for move in moves:
        end = move.to_square
        child = context.child(move)
        for base in chess.scan_forward(child.attacks_mask(end) & board.pieces_mask(chess.PAWN, not us)):
            chain = board.attacks_mask(base) & board.pieces_mask(chess.PAWN, not us) & ~EDGE_FILES
            for advanced in chess.scan_forward(chain):
                knights = board.attackers_mask(us, advanced) & board.knights
                if not knights:
                    continue
                # One defense reinforces the base. Another accepts the pawn
                # and gives up the base's protection of the advanced pawn.
                take = chess.Move(base, end)
                if not child.is_legal(take):
                    continue
                taken = play(child, take)
                lines = []
                for raid in taken.generate_legal_captures(from_mask=knights, to_mask=chess.BB_SQUARES[advanced]):
                    # If the rook's line is still open, it can take this knight.
                    _, reply = exchange_on(play(taken, raid), advanced)
                    lines.append((move, take, raid, *reply))
                if not lines:
                    continue
                for cover in child.generate_legal_moves(from_mask=child.pawns & EDGE_FILES,
                                                        to_mask=chess.BB_PAWN_ATTACKS[us][base]):
                    if child.is_capture(cover):
                        continue
                    defended = play(child, cover)
                    attack = chess.Move(end, base)
                    if not defended.is_legal(attack):
                        continue
                    back = chess.Move(cover.to_square, base)
                    if play(defended, attack).is_legal(back):
                        yield Explanation(move, "edge_pawn_attacks_base_of_chain_under_knight_pressure",
                                          ("The edge pawn challenges the base of a chain attacked by a knight."
                                           " The defender can reinforce the base with its edge pawn. Capturing"
                                           " instead gives the knight a chance to take the advanced pawn.",),
                                          lines=((move, cover, attack, back), *lines))
