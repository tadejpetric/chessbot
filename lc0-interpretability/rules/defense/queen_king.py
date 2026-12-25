"""King placement against queen checks, captures and pins."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import in_check, moves_by
from ..registry import rule


@rule(when=in_check)
def avoid_second_check_on_pawn_capture(context):
    board = context.board
    queen = board.checkers_mask() & board.queens
    if not queen:
        return
    pawns = board.pieces_mask(chess.PAWN, board.turn)
    escapes = {}
    for move in context.query(moves_by(chess.KING, capture=False)):
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=queen, to_mask=pawns):
            after = play(child, take)
            if not exchange_on(after, take.to_square)[0]:
                escapes.setdefault(take, []).append((move, after.is_check()))
    for take, candidates in escapes.items():
        checks = tuple((alternative, take) for alternative, check in candidates if check)
        if checks:
            for move, check in candidates:
                if not check:
                    yield Explanation(move, "avoid_another_queen_check_on_pawn_loss",
                                      ("After this escape, taking the loose pawn will not check.",
                                       "The same capture gives check after another escape."),
                                      bindings=(("pawn", take.to_square),), lines=((move, take), *checks))


@rule(moves=moves_by(chess.QUEEN))
def queen_pins_minor(context, moves):
    board = context.board
    us = board.turn
    minors = board.occupied_co[not us] & (board.bishops | board.knights)
    for move in moves:
        end = move.to_square
        child = context.child(move)
        for minor in chess.scan_forward(child.attacks_mask(end) & minors):
            if (board.is_pinned(not us, minor) or not child.is_pinned(not us, minor)
                    or not chess.BB_SQUARES[end] & child.pin_mask(not us, minor)
                    or context.captures_on_landing(move)):
                continue
            if board.piece_type_at(end) == chess.PAWN:
                yield Explanation(move, "queen_takes_free_pawn_pinning_minor",
                                  ("A pawn falls without a recapture and the queen pins a minor piece to the king.",),
                                  bindings=(("pinned", minor),), lines=((move,),))
            elif (not board.is_capture(move) and chess.square_distance(end, minor) == 1
                  and not child.is_attacked_by(not us, minor)):
                yield Explanation(move, "queen_pins_unguarded_minor_at_close_range",
                                  ("The queen attacks a loose minor along the king line."
                                   " No piece can interpose between queen and minor.",),
                                  bindings=(("pinned", minor),), lines=((move,),))


@rule(moves=moves_by(chess.KING, capture=False))
def king_defends_against_queen(context, moves):
    board = context.board
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, not us)
    if not queens:
        return
    minors = board.occupied_co[us] & (board.knights | board.bishops)
    for minor in chess.scan_forward(minors):
        if not board.attackers_mask(not us, minor) & queens or board.is_attacked_by(us, minor):
            continue
        cover = [m for m in moves if chess.BB_KING_ATTACKS[minor] & chess.BB_SQUARES[m.to_square]
                 and not board.is_castling(m)]
        pinned = tuple((m,) for m in cover if context.child(m).is_pinned(us, minor))
        if not pinned:
            continue
        for move in cover:
            child = context.child(move)
            if child.is_pinned(us, minor):
                continue
            for take in child.generate_legal_captures(from_mask=queens, to_mask=chess.BB_SQUARES[minor]):
                back = chess.Move(move.to_square, minor)
                if play(child, take).is_legal(back):
                    yield Explanation(move, "king_covers_loose_minor_without_queen_pin",
                                      ("The king can recapture if the queen takes the loose minor.",
                                       "Another defending king move would pin that minor."),
                                      bindings=(("minor", minor),), lines=((move, take, back), *pinned))


@rule(moves=moves_by(chess.KING, capture=False))
def king_joins_pawn_and_piece(context, moves):
    board = context.board
    us = board.turn
    if board.rooks or not all(board.pieces_mask(chess.QUEEN, color) for color in chess.COLORS):
        return
    pieces = (board.knights | board.bishops) & board.occupied_co[us]
    pawns = board.pieces_mask(chess.PAWN, us)
    for move in moves:
        if board.is_castling(move):
            continue
        guard = chess.BB_KING_ATTACKS[move.to_square]
        new = guard & ~chess.BB_KING_ATTACKS[move.from_square]
        if new & pieces and guard & pawns:
            yield Explanation(move, "king_joins_minor_and_pawn_in_queen_ending",
                              ("The king adds a guard to a minor piece while covering a pawn.",),
                              bindings=(("minor", chess.lsb(new & pieces)), ("pawn", chess.lsb(guard & pawns))),
                              lines=((move,),))


@rule(when=in_check)
def evade_without_bishop_followup(context):
    """Compare safe bishop checks available after different queen-check evasions."""
    board = context.board
    us = board.turn
    if board.rooks or not board.checkers_mask() & board.queens or not board.pieces_mask(chess.BISHOP, not us):
        return
    escapes, checks = [], []
    for move in context.query(moves_by(chess.KING, capture=False)):
        child = context.child(move)
        for reply in child.generate_legal_moves(from_mask=child.bishops):
            if child.gives_check(reply) and not exchange_on(play(child, reply), reply.to_square)[0]:
                checks.append((move, reply))
                break
        else:
            escapes.append(move)
    if not checks:
        return
    for move in escapes:
        yield Explanation(move, "queen_check_escape_avoids_bishop_followup",
                          ("Another escape permits a bishop check without losing material on the checking square.",
                           "This king move avoids that continuation."), lines=((move,), *checks))
        pawns = chess.BB_KING_ATTACKS[move.to_square] & board.pieces_mask(chess.PAWN, us)
        for pawn in chess.scan_forward(pawns):
            if board.attackers_mask(not us, pawn) & board.checkers_mask():
                yield Explanation(move, "escape_keeps_pawn_guard_without_bishop_check",
                                  ("The king also covers a pawn attacked by the checking queen.",),
                                  bindings=(("pawn", pawn),), lines=((move,), *checks))
