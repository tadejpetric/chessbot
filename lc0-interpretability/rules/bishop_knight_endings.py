"""King entry, knight forks and pawn breaks in bishop versus knight endings."""

import chess

from .core import Explanation
from .endgame import distance_to_center
from .geometry import exchange_on, play
from .queries import moves_by
from .registry import rule


def bishop_vs_knight(context):
    board = context.board
    return (not board.queens and not board.rooks and board.knights.bit_count() == board.bishops.bit_count() == 1
            and bool(board.knights & board.occupied_co[chess.WHITE]) != bool(board.bishops & board.occupied_co[chess.WHITE]))


@rule(when=bishop_vs_knight)
def escape_with_king_route(context):
    board = context.board
    if not board.is_check():
        return
    for escape in context.query(moves_by(chess.KING, capture=False)):
        if distance_to_center(escape.to_square) >= distance_to_center(escape.from_square):
            continue
        # Compare routes under the present attack map. The intervening
        # opponent move is unknown, so only the escape is a played line.
        ready = play(context.child(escape), chess.Move.null())
        steps = [m.to_square for m in ready.generate_legal_moves(from_mask=ready.kings)
                 if distance_to_center(m.to_square) < distance_to_center(escape.to_square)]
        if steps:
            yield Explanation(escape, "king_escapes_with_another_inward_step_available",
                              ("The king evades check toward the center and has a further inward step"
                               " outside the opponent's current control.",),
                              bindings=tuple(("next", step) for step in steps), lines=((escape,),))


def pawn_forks(child, knight):
    """Knight checks after a king approach followed by an actual pawn win."""
    checks = chess.BB_KNIGHT_ATTACKS[child.king(not child.turn)]
    pawns = child.pieces_mask(chess.PAWN, not child.turn)
    for jump in child.generate_legal_moves(from_mask=chess.BB_SQUARES[knight], to_mask=checks):
        targets = chess.BB_KNIGHT_ATTACKS[jump.to_square] & pawns
        if not targets or child.is_capture(jump):
            continue
        checked = play(child, jump)
        if exchange_on(checked, jump.to_square)[0]:
            continue
        for flight in checked.generate_legal_moves(from_mask=checked.kings):
            after = play(checked, flight)
            for take in after.generate_legal_captures(from_mask=checked.knights, to_mask=targets):
                if not exchange_on(play(after, take), take.to_square)[0]:
                    yield jump, flight, take
                    break
            else:
                continue
            break


@rule(when=bishop_vs_knight)
def prepare_king_entry(context):
    board = context.board
    us = board.turn
    knight = chess.lsb(board.knights)
    if board.color_at(knight) == us or board.attacks_mask(knight) & board.pieces_mask(chess.PAWN, us):
        return
    for entry in context.query(moves_by(chess.KING, capture=False)):
        if (distance_to_center(entry.to_square) >= distance_to_center(entry.from_square)
                or not chess.BB_KING_ATTACKS[entry.to_square] & board.knights):
            continue
        forks = tuple(pawn_forks(context.child(entry), knight))
        if len(forks) < 2:
            continue
        for move in context.query(moves_by(chess.BISHOP, capture=False)):
            if context.captures_on_landing(move):
                continue
            child = context.child(move)
            defenses = []
            for jump, _, _ in forks:
                take = chess.Move(move.to_square, jump.to_square)
                if child.is_legal(jump) and play(child, jump).is_legal(take):
                    defenses.append((move, jump, take))
            if len(defenses) == len(forks):
                yield Explanation(move, "bishop_covers_knight_forks_before_king_entry",
                                  ("Advancing the king to attack the knight allows multiple checks that fork pawns."
                                   " The bishop can cover all those checking squares first.",),
                                  bindings=(("entry", entry.to_square), ("knight", knight)),
                                  lines=tuple(defenses) + tuple((entry, *line) for line in forks))


@rule(when=bishop_vs_knight)
def challenge_knight(context):
    board = context.board
    knight = chess.lsb(board.knights)
    if board.color_at(knight) == board.turn:
        return
    for move in context.query(moves_by(chess.BISHOP, capture=False)):
        child = context.child(move)
        if not child.attacks_mask(move.to_square) & board.knights or context.captures_on_landing(move):
            continue
        if board.attackers_mask(not board.turn, knight) & board.kings:
            yield Explanation(move, "bishop_offers_trade_of_king_defended_knight",
                              ("The bishop reaches a safe square attacking the knight under its king's cover.",),
                              bindings=(("knight", knight),), lines=((move,),))


@rule(when=bishop_vs_knight)
def evade_bishop(context):
    board = context.board
    us = board.turn
    knight = chess.lsb(board.knights)
    if board.color_at(knight) != us or not board.attackers_mask(not us, knight) & board.bishops:
        return
    for move in context.query(moves_by(chess.KNIGHT, capture=False)):
        if context.captures_on_landing(move):
            continue
        ready = play(context.child(move), chess.Move.null())
        for jump in ready.generate_legal_moves(from_mask=ready.knights):
            end = jump.to_square
            if (end == knight or not ready.attackers_mask(us, end) & board.pawns
                    or ready.is_capture(jump) or exchange_on(play(ready, jump), end)[0]):
                continue
            for pawn in chess.scan_forward(chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.PAWN, not us)):
                if not board.is_attacked_by(not us, pawn):
                    yield Explanation(move, "knight_evades_bishop_with_route_to_pawn_threat",
                                      ("The knight leaves the bishop's attack and can reach a pawn-supported"
                                       " square attacking an unguarded pawn.",),
                                      bindings=(("post", end), ("pawn", pawn)), lines=((move,),))


@rule(when=bishop_vs_knight)
def king_backs_break(context):
    """Support the front pawn so its guard can advance despite a knight chase."""
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    if not board.pieces_mask(chess.KNIGHT, not us):
        return
    for move in context.query(moves_by(chess.KING, capture=False)):
        new_cover = (own & chess.BB_KING_ATTACKS[move.to_square] & ~chess.BB_KING_ATTACKS[move.from_square])
        if not new_cover:
            continue
        child = context.child(move)
        for guard in chess.scan_forward(own):
            if not chess.BB_PAWN_ATTACKS[us][guard] & new_cover:
                continue
            for chase in child.generate_legal_moves(from_mask=child.knights, to_mask=chess.BB_KNIGHT_ATTACKS[guard]):
                if child.is_capture(chase):
                    continue
                attacked = play(child, chase)
                push = chess.Move(guard, guard + (8 if us else -8))
                if (not attacked.is_legal(push) or exchange_on(attacked, chase.to_square)[0]
                        or not chess.BB_PAWN_ATTACKS[us][push.to_square] & board.pieces_mask(chess.PAWN, not us)):
                    continue
                advanced = play(attacked, push)
                jumps = chess.BB_KING_ATTACKS[move.to_square] & chess.BB_KNIGHT_ATTACKS[push.to_square]
                for jump in advanced.generate_legal_moves(from_mask=advanced.knights, to_mask=jumps):
                    take = chess.Move(move.to_square, jump.to_square)
                    if play(advanced, jump).is_legal(take):
                        yield Explanation(move, "king_backs_break_and_can_take_knight_pursuing_pawn",
                                          ("The king takes over defense of the advanced pawn."
                                           " When its supporting pawn advances under knight attack, the king"
                                           " can take the knight if it follows that pawn.",),
                                          bindings=(("pawn", chess.lsb(new_cover)),),
                                          lines=((move, chase, push, jump, take),))


@rule(when=bishop_vs_knight)
def king_covers_knight_check(context):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.KNIGHT, us):
        return
    for move in context.query(moves_by(chess.KING, capture=False)):
        if distance_to_center(move.to_square) >= distance_to_center(move.from_square):
            continue
        covered = (chess.BB_KING_ATTACKS[move.to_square] & ~chess.BB_KING_ATTACKS[move.from_square])
        child = context.child(move)
        for entry in child.generate_legal_moves(from_mask=child.kings):
            if distance_to_center(entry.to_square) >= distance_to_center(entry.from_square):
                continue
            entered = play(child, entry)
            checks = chess.BB_KNIGHT_ATTACKS[entry.to_square] & covered
            for jump in entered.generate_legal_moves(from_mask=entered.knights, to_mask=checks):
                if entered.is_capture(jump):
                    continue
                checked = play(entered, jump)
                for take in checked.generate_legal_captures(from_mask=checked.bishops,
                                                            to_mask=chess.BB_SQUARES[jump.to_square]):
                    back = chess.Move(move.to_square, jump.to_square)
                    if play(checked, take).is_legal(back):
                        yield Explanation(move, "king_covers_knight_check_against_central_entry",
                                          ("If the other king advances, a knight check is available"
                                           " and our king can recapture the bishop on that square.",),
                                          lines=((move, entry, jump, take, back),))


@rule(when=bishop_vs_knight)
def checking_knight(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.KNIGHT, check=True)):
        if not board.attackers_mask(us, move.to_square) & board.kings:
            continue
        pawns = chess.BB_KNIGHT_ATTACKS[move.to_square] & board.pieces_mask(chess.PAWN, not us)
        if pawns:
            yield Explanation(move, "knight_checks_from_king_cover_and_attacks_pawn",
                              ("The knight checks under its king's protection and also attacks a pawn.",),
                              bindings=(("pawn", chess.lsb(pawns)),), lines=((move,),))

    for move in context.query(moves_by(chess.KING, capture=False)):
        for checker in chess.scan_forward(board.checkers_mask() & board.knights):
            pawns = board.attacks_mask(checker) & board.pieces_mask(chess.PAWN, us)
            protected = pawns & chess.BB_KING_ATTACKS[move.to_square]
            if protected:
                yield Explanation(move, "king_guards_pawn_under_knight_check",
                                  ("While evading the knight check the king protects a pawn the knight attacks.",),
                                  bindings=(("pawn", chess.lsb(protected)),), lines=((move,),))
