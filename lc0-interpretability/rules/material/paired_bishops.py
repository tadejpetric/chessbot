"""A rook under bishop attack and the two bishops it can line up."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by
from ..registry import rule


@rule(moves=moves_by(chess.ROOK, target=chess.PAWN))
def invade_while_escaping_bishop(context, moves):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_6 if us else chess.BB_RANK_3
    for move in moves:
        start, end = move.from_square, move.to_square
        if not (chess.BB_SQUARES[end] & third and chess.square_file(start) == chess.square_file(end)):
            continue
        bishops = board.attackers_mask(not us, start) & board.bishops
        if bishops and not context.captures_on_landing(move):
            yield Explanation(move, "rook_escapes_bishop_down_file_taking_loose_third_rank_pawn",
                              ("The rook evades the bishop and takes a pawn on the opponent's third rank without recapture.",),
                              bindings=(("bishop", chess.lsb(bishops)),), lines=((move,),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def slide_toward_other_bishop(context, moves):
    board = context.board
    us = board.turn
    bishops = board.pieces_mask(chess.BISHOP, not us)
    if chess.popcount(bishops) < 2:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        if chess.square_rank(start) != chess.square_rank(end):
            continue
        attackers = board.attackers_mask(not us, start) & bishops
        if not attackers or context.captures_on_landing(move):
            continue
        child = context.child(move)
        file = chess.BB_FILES[chess.square_file(end)]
        for bishop in chess.scan_forward(bishops & file & ~attackers):
            # The chasing bishop may screen its partner. If it leaves the
            # file to take a piece, the rook reaches the second bishop.
            blockers = chess.between(end, bishop) & child.occupied
            if blockers and (chess.popcount(blockers) != 1 or not blockers & attackers):
                continue
            if blockers or child.attacks_mask(end) & board.pieces_mask(chess.PAWN, not us):
                yield Explanation(move, "chased_rook_slides_onto_other_bishops_file",
                                  ("The rook sidesteps the bishop onto the file of its partner, directly or through the chasing bishop.",),
                                  bindings=(("attacker", chess.lsb(attackers)), ("other", bishop)))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_forks_rook_and_pinned_knight(context, moves):
    board = context.board
    us = board.turn
    rooks = board.pieces_mask(chess.ROOK, not us)
    if chess.popcount(rooks) < 2:
        return
    for move in moves:
        end = move.to_square
        child = context.child(move)
        targets = child.attacks_mask(end)
        if not targets & rooks or context.captures_on_landing(move):
            continue
        for knight in chess.scan_forward(targets & board.pieces_mask(chess.KNIGHT, not us)):
            for rear in chess.scan_forward(rooks & ~targets):
                if chess.between(end, rear) & child.occupied == chess.BB_SQUARES[knight]:
                    yield Explanation(move, "bishop_attacks_rook_and_pins_knight_to_other_rook",
                                      ("The bishop attacks a rook and pins a knight to the second rook.",),
                                      bindings=(("rook", chess.lsb(targets & rooks)), ("knight", knight), ("rear", rear)))


@rule(moves=moves_by(chess.ROOK, capture=False))
def both_rooks_counterattack_bishops(context, moves):
    board = context.board
    us = board.turn
    bishops = board.pieces_mask(chess.BISHOP, not us)
    if chess.popcount(bishops) < 2:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        chasing = board.attackers_mask(not us, start) & bishops
        if not chasing or context.captures_on_landing(move):
            continue
        child = context.child(move)
        hits = child.attacks_mask(end) & chasing
        if not hits:
            continue
        for bishop in chess.scan_forward(bishops & ~hits):
            if (child.attackers_mask(us, bishop) & child.rooks & ~chess.BB_SQUARES[end]
                    and not child.is_attacked_by(not us, bishop)):
                yield Explanation(move, "rook_evades_bishop_leaving_both_bishops_under_rook_attack",
                                  ("The rook evades and attacks its pursuer while the other rook attacks the second bishop.",),
                                  bindings=(("chaser", chess.lsb(hits)), ("other", bishop)))


@rule(moves=moves_by(chess.BISHOP, target=chess.PAWN))
def bishop_leaves_double_rook_attack(context, moves):
    board = context.board
    us = board.turn
    bishops = board.pieces_mask(chess.BISHOP, us)
    if chess.popcount(bishops) < 2:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        chasing = board.attackers_mask(not us, start) & board.rooks
        if not chasing or exchange_on(context.child(move), end)[0]:
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=child.rooks & ~chasing, to_mask=bishops):
            if not exchange_on(play(child, take), take.to_square)[0]:
                yield Explanation(move, "bishop_wins_pawn_escaping_simultaneous_rook_attacks",
                                  ("Both bishops face rooks. One escapes with a pawn while the other can still be taken.",),
                                  lines=((move, take),))
