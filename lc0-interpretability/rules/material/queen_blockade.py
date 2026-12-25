"""Access to an advanced passer when a minor piece blocks its next step."""

import chess

from ..core import Explanation
from ..defense.queen_checks import safe_queen_checks
from ..geometry import exchange_on, play
from ..queries import moves_by, passed_pawns
from ..registry import rule
from .queen_passer import queen_ending


def sixth_rank_passers(board, color):
    for pawn in passed_pawns(board, color):
        if chess.square_rank(pawn) == (5 if color else 2):
            yield pawn, pawn + (8 if color else -8)


def blockades(board, color):
    """The passer belongs to color and the opposing minor has queen support."""
    for pawn, stop in sixth_rank_passers(board, color):
        if (board.piece_type_at(stop) in (chess.KNIGHT, chess.BISHOP)
                and board.color_at(stop) != color and board.attackers_mask(not color, stop) & board.queens):
            yield pawn, stop


def forks_after_queen_leaves(context, move, queen, check_square):
    """Look for a queen move that would instead allow a checking fork of the minor."""
    board = context.board
    fork = chess.Move(queen, check_square)
    take = chess.Move(check_square, move.from_square)
    for alternative in context.query(moves_by(chess.QUEEN, capture=False, check=False)):
        child = context.child(alternative)
        if not child.is_legal(fork) or not child.gives_check(fork):
            continue
        checked = play(child, fork)
        replies = tuple(checked.legal_moves)
        if len(replies) != 1:
            continue
        after = play(checked, replies[0])
        if after.is_legal(take) and not exchange_on(play(after, take), take.to_square)[0]:
            yield alternative, fork, replies[0], take


@rule(when=queen_ending)
def minor_stops_pawn_and_check(context):
    board = context.board
    us = board.turn
    for pawn, stop in sixth_rank_passers(board, not us):
        for move in board.generate_legal_moves(from_mask=board.knights | board.bishops,
                                                to_mask=chess.BB_SQUARES[stop]):
            child = context.child(move)
            if (not child.attackers_mask(us, stop) & board.queens or exchange_on(child, stop)[0]):
                continue
            for queen in chess.scan_forward(board.attackers_mask(not us, stop) & board.queens):
                for square in chess.scan_forward(chess.BB_PAWN_ATTACKS[not us][pawn]):
                    if not chess.between(queen, square) & chess.BB_SQUARES[stop]:
                        continue
                    lines = tuple(forks_after_queen_leaves(context, move, queen, square))
                    if not lines:
                        continue
                    yield Explanation(move, "guarded_blockade_cuts_off_pawn_supported_queen_fork",
                                      ("The minor blockades the passer with queen support.",
                                       "It cuts off a queen check on a square protected by the passer."
                                       " Moving the defending queen instead can lose the minor."),
                                      bindings=(("pawn", pawn), ("fork", square)), lines=((move,), *lines))


@rule(when=queen_ending)
def check_attacking_blockader(context):
    board = context.board
    for pawn, stop in blockades(board, board.turn):
        for move in context.query(moves_by(chess.QUEEN, check=True)):
            child = context.child(move)
            if (child.attacks_mask(move.to_square) & chess.BB_SQUARES[stop]
                    and not exchange_on(child, move.to_square)[0]):
                yield Explanation(move, "queen_check_attacks_defended_blockader",
                                  ("The queen checks while attacking the minor blocking the passed pawn.",),
                                  bindings=(("pawn", pawn), ("blockader", stop)), lines=((move,),))


def exchange_on_exit(child, bishop, knight, push):
    """A knight leaves its post, the bishop takes, the queen retakes and the pawn runs."""
    for jump in child.generate_legal_moves(from_mask=chess.BB_SQUARES[knight],
                                           to_mask=child.attacks_mask(bishop) & ~child.occupied):
        take = chess.Move(bishop, jump.to_square)
        after = play(child, jump)
        if not after.is_legal(take):
            continue
        taken = play(after, take)
        for back in taken.generate_legal_captures(from_mask=taken.queens, to_mask=chess.BB_SQUARES[jump.to_square]):
            ready = play(taken, back)
            if ready.is_legal(push) and not exchange_on(play(ready, push), push.to_square)[0]:
                yield jump, take, back, push
                break


@rule(when=queen_ending)
def bishop_restricts_blockader(context):
    board = context.board
    for pawn, stop in blockades(board, board.turn):
        if board.piece_type_at(stop) != chess.KNIGHT:
            continue
        for move in context.query(moves_by(chess.BISHOP, capture=False, check=False)):
            child = context.child(move)
            added = child.attacks_mask(move.to_square) & ~board.attacks_mask(move.from_square)
            if (added & chess.BB_KNIGHT_ATTACKS[stop]).bit_count() < 2:
                continue
            if exchange_on(child, move.to_square)[0]:
                continue
            lines = tuple((move, *line) for line in exchange_on_exit(child, move.to_square, stop, chess.Move(pawn, stop)))
            if len(lines) >= 2:
                yield Explanation(move, "bishop_covers_exits_of_blockading_knight",
                                  (f"The bishop can take the blockading knight on {len(lines)} different exits.",
                                   "After each queen recapture the passer can advance without an immediate loss."),
                                  bindings=(("pawn", pawn), ("knight", stop)), lines=lines)


@rule(when=queen_ending)
def approach_blockade(context):
    board = context.board
    us = board.turn
    for pawn, stop in blockades(board, not us):
        if not board.attackers_mask(not us, stop) & board.queens:
            continue
        for move in context.query(moves_by(chess.KING, capture=False)):
            start, end = move.from_square, move.to_square
            new = chess.BB_KING_ATTACKS[end] & ~chess.BB_KING_ATTACKS[start]
            for queen in chess.scan_forward(board.attackers_mask(us, stop) & board.queens):
                if (board.is_check() and chess.square_distance(end, stop) == 2
                        and new & chess.between(queen, stop)):
                    yield Explanation(move, "king_covers_queen_route_to_blockader",
                                      ("The king escapes check and covers a square on the queen's line"
                                       " of defense of the blockading piece.",),
                                      bindings=(("blockader", stop), ("queen", queen)), lines=((move,),))
            if (chess.square_distance(end, stop) < chess.square_distance(start, stop)
                    and chess.BB_KING_ATTACKS[end] & board.pieces_mask(chess.PAWN, us)
                    and new & board.attackers_mask(us, stop) & board.queens):
                yield Explanation(move, "king_approaches_blockade_covering_queen_and_pawn",
                                  ("The king approaches the blockade and covers both a pawn and"
                                   " the queen defending the blockader.",),
                                  bindings=(("blockader", stop),), lines=((move,),))


@rule(when=queen_ending)
def queen_pressures_passer(context):
    board = context.board
    us = board.turn
    for pawn, stop in blockades(board, not us):
        pair = chess.BB_SQUARES[stop] | chess.BB_SQUARES[pawn]
        for move in context.query(moves_by(chess.QUEEN, capture=False)):
            child = context.child(move)
            end = move.to_square
            if (child.attacks_mask(end) & pair == pair and not exchange_on(child, end)[0]
                    and not child.is_attacked_by(not us, pawn)):
                yield Explanation(move, "queen_targets_loose_passer_while_guarding_blockader",
                                  ("The queen attacks the undefended passer while keeping the blockader covered.",),
                                  bindings=(("pawn", pawn), ("blockader", stop)), lines=((move,),))


@rule(when=queen_ending)
def queen_check_attacking_shelter(context):
    board = context.board
    us = board.turn
    king = board.king(not us)
    if king is None or not any(blockades(board, us)):
        return
    shelter = chess.BB_KING_ATTACKS[king] & board.pieces_mask(chess.PAWN, not us)
    for move in context.query(moves_by(chess.QUEEN, check=True)):
        child = context.child(move)
        targets = child.attacks_mask(move.to_square) & shelter
        if not targets or context.captures_on_landing(move):
            continue
        replies = tuple(child.legal_moves)
        if replies and all(reply.from_square == king for reply in replies):
            yield Explanation(move, "queen_forces_king_move_attacking_shelter_during_blockade",
                              ("With the passer blockaded, the queen attacks a pawn beside the king"
                               " and every legal answer moves the king.",),
                              bindings=(("pawn", chess.lsb(targets)),),
                              lines=tuple((move, reply) for reply in replies))


def last_move_added_guard(board, targets):
    """Which occupied targets did the opponent's last move newly cover?"""
    if not board.move_stack or not board.peek():
        return chess.BB_EMPTY
    last = board.peek()
    before = board.copy(stack=1).root()
    return targets & board.attacks_mask(last.to_square) & ~before.attacks_mask(last.from_square)


@rule(when=queen_ending)
def press_blockade_and_shelter(context):
    board = context.board
    us = board.turn
    king = board.king(not us)
    if king is None:
        return
    shelter = chess.BB_KING_ATTACKS[king] & board.pieces_mask(chess.PAWN, not us)
    for pawn, stop in blockades(board, us):
        guarded = chess.BB_PAWN_ATTACKS[us][pawn]
        for move in context.query(moves_by(chess.QUEEN, capture=False, check=False)):
            end = move.to_square
            if not guarded & chess.BB_SQUARES[end]:
                continue
            child = context.child(move)
            attacks = child.attacks_mask(end)
            if (not attacks & chess.BB_SQUARES[stop] or not attacks & shelter
                    or not attacks & chess.BB_SQUARES[pawn] or exchange_on(child, end)[0]):
                continue
            targets = (attacks & shelter) | chess.BB_SQUARES[stop]
            roles = (("passer", pawn), ("blockader", stop), ("shelter", chess.lsb(attacks & shelter)))
            yield Explanation(move, "queen_and_passer_support_each_other_attacking_blockade_and_shelter",
                              ("The queen and passed pawn cover each other."
                               " The queen attacks both the blockading minor and a pawn beside the king.",),
                              bindings=roles, lines=((move,),))
            if added := last_move_added_guard(board, targets):
                yield Explanation(move, "queen_pressures_newly_reinforced_blockade_and_shelter",
                                  ("The last move reinforced one of the two targets."
                                   " The queen can keep both under pressure from the passer's cover.",),
                                  bindings=(*roles, ("reinforced", chess.lsb(added))), lines=((move,),))


def checking_fork(board, queen):
    """A safe further check by this queen also attacks an undefended minor."""
    for check in safe_queen_checks(board):
        if check.from_square != queen:
            continue
        after = play(board, check)
        targets = after.attacks_mask(check.to_square) & (after.knights | after.bishops)
        for square in chess.scan_forward(targets & after.occupied_co[after.turn]):
            if not after.is_attacked_by(after.turn, square):
                return check


@rule(when=queen_ending)
def queen_checks_before_restoring_guard(context):
    board = context.board
    us = board.turn
    for pawn, stop in blockades(board, not us):
        if not board.attackers_mask(not us, stop) & board.queens:
            continue
        for move in context.query(moves_by(chess.QUEEN, capture=False, check=True)):
            if not board.attacks_mask(move.from_square) & chess.BB_SQUARES[stop]:
                continue
            child = context.child(move)
            if child.is_attacked_by(us, stop) or exchange_on(child, move.to_square)[0]:
                continue
            back = chess.Move(move.to_square, move.from_square)
            forks, returns = [], []
            for escape in child.generate_legal_moves(from_mask=child.kings):
                ready = play(child, escape)
                if check := checking_fork(ready, move.to_square):
                    forks.append((move, escape, check))
                elif ready.is_legal(back) and not exchange_on(play(ready, back), back.to_square)[0]:
                    returns.append((move, escape, back))
            if forks and returns:
                yield Explanation(move, "queen_check_leaves_blockade_with_fork_or_return",
                                  ("The queen can leave the blockader with check."
                                   " One king escape allows a checking fork of a loose minor."
                                   " Another allows the queen to return to the defense.",),
                                  bindings=(("blockader", stop), ("pawn", pawn)), lines=tuple(forks + returns))


@rule(when=queen_ending)
def queen_restores_blockade_guard(context):
    board = context.board
    us = board.turn
    for pawn, stop in sixth_rank_passers(board, not us):
        if not chess.BB_SQUARES[stop] & (board.knights | board.bishops) & board.occupied_co[us]:
            continue
        if not board.attackers_mask(not us, stop) & board.queens or board.is_attacked_by(us, stop):
            continue
        for move in context.query(moves_by(chess.QUEEN, capture=False, check=False)):
            child = context.child(move)
            end = move.to_square
            attacks = child.attacks_mask(end)
            if not attacks & chess.BB_SQUARES[stop] or exchange_on(child, end)[0]:
                continue
            for take in child.generate_legal_captures(from_mask=child.queens, to_mask=chess.BB_SQUARES[stop]):
                back = chess.Move(end, stop)
                if not play(child, take).is_legal(back):
                    continue
                friends = attacks & child.pieces_mask(chess.PAWN, us)
                if friends and attacks & child.pieces_mask(chess.PAWN, not us):
                    yield Explanation(move, "queen_restores_blockade_guard_with_pawn_pressure",
                                      ("The queen can recapture on the attacked blockade square,"
                                       " covers a friendly pawn and attacks an opposing pawn.",),
                                      bindings=(("blockader", stop), ("pawn", pawn)), lines=((move, take, back),))
