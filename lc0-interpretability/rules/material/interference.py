"""Cutting off the guard of a pinned piece and freeing it to counterattack."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by
from ..registry import rule


@rule()
def interfere_with_guard(context):
    board = context.board
    us = board.turn
    them = not us
    pinned = board.occupied_co[them] & ~board.kings
    sliders = (board.queens | board.rooks | board.bishops) & board.occupied_co[them]
    if not sliders:
        return
    for target in chess.scan_forward(pinned):
        if not board.is_pinned(them, target):
            continue
        guards = board.attackers_mask(them, target) & sliders
        if not guards or exchange_on(board, target)[0]:
            continue
        for guard in chess.scan_forward(guards):
            between = chess.between(guard, target)
            for move in board.generate_legal_moves(to_mask=between):
                child = context.child(move)
                if child.is_check() or exchange_on(child, move.to_square)[0]:
                    continue
                # A guard can attack along the blocked ray, but the
                # interposing piece may have a tactical answer.
                take = chess.Move(guard, move.to_square)
                if not child.is_legal(take):
                    continue
                gain, line = exchange_on(play(child, take), move.to_square)
                if not gain:
                    continue
                threat = play(child, chess.Move.null())
                gain, captures = exchange_on(threat, target)
                if gain and threat.gives_check(captures[0]) and child.is_pinned(them, target):
                    yield Explanation(move, "interpose_to_win_pinned_piece_with_check",
                                      ("The move cuts a defender off from the pinned piece."
                                       " Taking the blocker allows a recapture. A capture with check now threatens.",),
                                      bindings=(("pinned", target), ("guard", guard),
                                                ("threat_from", captures[0].from_square)),
                                      lines=((move, take, *line),))


@rule(moves=moves_by(chess.KING, capture=False))
def free_pinned_piece_to_attack(context, moves):
    board = context.board
    us = board.turn
    sliders = (board.queens | board.rooks | board.bishops) & board.occupied_co[us]
    targets = board.occupied_co[not us] & ~board.kings & ~board.pawns
    for pinned in chess.scan_forward(sliders):
        if not board.is_pinned(us, pinned):
            continue
        # A geometric pin alone is insufficient. Verify that the
        # opponent could profitably take the pinned piece with check.
        if board.is_check():
            continue
        threat = play(board, chess.Move.null())
        gain, captures = exchange_on(threat, pinned)
        if not gain or not threat.gives_check(captures[0]):
            continue
        for target in chess.scan_forward(board.attacks_mask(pinned) & targets):
            guards = board.attackers_mask(us, target) & sliders & ~chess.BB_SQUARES[pinned]
            if not any(chess.between(guard, pinned) & chess.BB_SQUARES[target]
                       for guard in chess.scan_forward(guards)):
                continue
            take = chess.Move(pinned, target)
            if board.is_legal(take):
                continue
            for move in moves:
                child = context.child(move)
                if not child.is_pinned(us, pinned) and play(child, chess.Move.null()).is_legal(take):
                    yield Explanation(move, "king_unpins_slider_to_attack_blocker",
                                      ("The king releases a pinned piece so that both sliders"
                                       " can attack the piece between them.",),
                                      bindings=(("released", pinned), ("blocker", target)))
