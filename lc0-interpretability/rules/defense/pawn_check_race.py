"""A king move can change the order of captures in a pawn race."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, material_gain, play
from ..queries import moves_by
from ..registry import rule


def counterattack_lines(context, chase, victim):
    """Test a two-push counterattack on a defender of the chasing pawn.

    The chaser may be able to take with check first. Include the reply
    and, when possible, the attacked pieces' captures of the counterpawn.
    """
    board = context.board
    us = board.turn
    defenders = board.attackers_mask(not us, chase.to_square) & ~board.pawns
    for start in context.query(moves_by(chess.PAWN, capture=False)):
        fork_square = start.to_square + (8 if us else -8)
        if start.promotion or not 0 <= fork_square < 64:
            continue
        targets = chess.BB_PAWN_ATTACKS[us][fork_square] & board.occupied_co[not us]
        if not targets & defenders:
            continue
        after_start = context.child(start)
        if not after_start.is_legal(chase) or after_start.is_capture(chase):
            continue
        attacked = play(after_start, chase)
        advance = chess.Move(start.to_square, fork_square)
        if not attacked.is_legal(advance):
            continue
        counter = play(attacked, advance)
        check = chess.Move(chase.to_square, victim)
        if not counter.is_legal(check) or not counter.gives_check(check):
            continue
        checked = play(counter, check)
        for reply in checked.generate_legal_captures(to_mask=chess.BB_SQUARES[victim]):
            after = play(checked, reply)
            line = (start, chase, advance, check, reply)
            escapes = tuple(after.generate_legal_captures(from_mask=targets, to_mask=chess.BB_SQUARES[fork_square]))
            if escapes:
                for escape in escapes:
                    yield (*line, escape)
            else:
                yield line


def protected_retreats(attacked, victim):
    """Safe destinations for the attacked piece under its own king's cover."""
    king = attacked.king(attacked.turn)
    if king is None:
        return
    for move in attacked.generate_legal_moves(from_mask=chess.BB_SQUARES[victim],
                                             to_mask=chess.BB_KING_ATTACKS[king]):
        if not exchange_on(play(attacked, move), move.to_square)[0]:
            yield move


def drops_shelter_with_check(child, king):
    shelter = chess.BB_KING_ATTACKS[king] & child.pawns
    for take in child.generate_legal_captures(to_mask=shelter):
        if child.gives_check(take) and material_gain(child, take) > exchange_on(play(child, take), take.to_square)[0]:
            return True
    return False


@rule(moves=moves_by(chess.KING, capture=False))
def step_away_from_chasing_pawn(context, moves):
    board = context.board
    us = board.turn
    pieces = board.occupied_co[us] & ~(board.kings | board.pawns)
    for move in moves:
        if board.is_castling(move):
            continue
        # A capture by their pawn here gives check on the old king square.
        victims = (pieces & chess.BB_PAWN_ATTACKS[us][move.from_square]
                   & ~chess.BB_PAWN_ATTACKS[us][move.to_square])
        if not victims:
            continue
        child = context.child(move)
        if drops_shelter_with_check(child, move.to_square):
            continue
        for push in child.generate_legal_moves(from_mask=child.pawns):
            targets = victims & chess.BB_PAWN_ATTACKS[not us][push.to_square]
            if not targets or child.is_capture(push) or push.promotion:
                continue
            attacked = play(child, push)
            if exchange_on(attacked, push.to_square)[0]:
                continue
            for victim in chess.scan_forward(targets):
                retreats = tuple(protected_retreats(attacked, victim))
                if not retreats:
                    continue
                lines = tuple((move, push, escape) for escape in retreats)
                bindings = (("victim", victim), ("pawn", push.from_square))
                yield Explanation(move, "king_avoids_pawn_check_and_covers_piece_retreat",
                                  ("After a pawn chase the king covers a safe retreat."
                                   " A capture on the old piece square would no longer give pawn check.",),
                                  bindings=bindings, lines=lines)
                rivals = tuple(counterattack_lines(context, push, victim))
                if rivals and len(retreats) > 1:
                    yield Explanation(move, "king_keeps_multiple_retreats_when_pawn_check_answers_counterattack",
                                      ("In a competing pawn race the pawn can take with check even when its defender is attacked."
                                       " Moving the king leaves multiple safe retreats for the chased piece.",),
                                      bindings=bindings, lines=lines + rivals)
