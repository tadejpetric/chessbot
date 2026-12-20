"""Simultaneous attacks by pawns on opposing pieces."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, material_gain, play
from ..queries import moves_by
from ..registry import rule


def recovery_lines(after, invader, pawn):
    """Can we recover the invading pawn after each recapture of our pawn?"""
    lines = []
    for take in after.generate_legal_captures(to_mask=chess.BB_SQUARES[pawn]):
        gain, line = exchange_on(play(after, take), invader)
        if gain < material_gain(after, take):
            return None
        lines.append((take, *line))
    return lines


def check_before_recovery(after, invader, pawn):
    """Try a capture with check before collecting a pawn threatening promotion."""
    us = not after.turn
    seventh = chess.BB_RANK_2 if us else chess.BB_RANK_7
    for advance in after.generate_legal_captures(from_mask=chess.BB_SQUARES[invader], to_mask=seventh):
        race = play(after, advance)
        for check in race.generate_legal_captures(from_mask=chess.BB_SQUARES[pawn]):
            if not race.gives_check(check):
                continue
            checked = play(race, check)
            cost, replies = exchange_on(checked, check.to_square)
            if not replies or cost > material_gain(race, check):
                continue
            for reply in replies:
                checked = play(checked, reply)
            if checked.turn != us:
                continue
            gain, back = exchange_on(checked, advance.to_square)
            if gain >= material_gain(after, advance):
                yield (advance, check, *replies, *back)


@rule(moves=moves_by(chess.PAWN, capture=False))
def counterattack_by_pawn(context, moves):
    board = context.board
    us = board.turn
    pieces = board.occupied & ~(board.pawns | board.kings)
    for move in moves:
        targets = chess.BB_PAWN_ATTACKS[us][move.to_square] & pieces & board.occupied_co[not us]
        if not targets or move.promotion or context.captures_on_landing(move):
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=child.pawns, to_mask=pieces):
            if take.promotion:
                continue
            reply = play(child, take)
            for counter in reply.generate_legal_captures(from_mask=chess.BB_SQUARES[move.to_square], to_mask=targets):
                if counter.promotion or material_gain(reply, counter) < material_gain(child, take):
                    continue
                after = play(reply, counter)
                recoveries = recovery_lines(after, take.to_square, counter.to_square)
                if recoveries is None:
                    continue
                start = (move, take, counter)
                checks = check_before_recovery(after, take.to_square, counter.to_square)
                lines = tuple((*start, *line) for line in (*recoveries, *checks))
                yield Explanation(move, "counterpawn_can_match_piece_capture_and_recover_pawn",
                                  ("After a pawn takes our piece, the advancing pawn can take a piece of equal or greater value."
                                   " If that pawn is recaptured, we can take the invading pawn.",),
                                  lines=lines or (start,))
