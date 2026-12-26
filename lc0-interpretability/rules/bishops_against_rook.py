"""Coordinating the bishop pair against a rook and an outside pawn."""

import chess

from .core import Explanation
from .geometry import exchange_on, play
from .queries import EDGE_FILES, moves_by, passed_pawns
from .registry import rule


def bishops_against_rook(context):
    board = context.board
    us = board.turn
    return (not board.queens and board.pieces_mask(chess.BISHOP, us).bit_count() >= 2
            and board.pieces_mask(chess.ROOK, not us))


@rule(when=bishops_against_rook)
def stop_rook_pawn(context):
    board = context.board
    us = board.turn
    rooks = board.pieces_mask(chess.ROOK, not us)
    for pawn in passed_pawns(board, not us):
        if not chess.BB_SQUARES[pawn] & EDGE_FILES:
            continue
        front = pawn + (-8 if us else 8)
        if board.piece_at(front) or chess.BB_SQUARES[front] & chess.BB_BACKRANKS:
            continue
        push = chess.Move(pawn, front)
        for move in context.query(moves_by(chess.BISHOP, capture=False)):
            start, end = move.from_square, move.to_square
            child = context.child(move)
            if child.is_check() or exchange_on(child, end)[0]:
                continue
            targets = child.attacks_mask(end)
            if targets & chess.BB_SQUARES[pawn] and not child.is_pinned(us, end):
                yield Explanation(move, "bishop_pair_targets_outside_passer",
                                  ("One bishop of the pair attacks the opposing passed pawn.",),
                                  bindings=(("pawn", pawn),))
                for take in context.captures_on_landing(move):
                    rook = take.from_square
                    if not rooks & chess.BB_SQUARES[rook]:
                        continue
                    after = play(child, take)
                    for back in after.generate_legal_captures(from_mask=after.rooks, to_mask=chess.BB_SQUARES[end]):
                        if chess.between(rook, back.from_square) & chess.BB_SQUARES[end]:
                            yield Explanation(move, "bishop_interposes_between_rooks_aiming_at_passer",
                                              ("The bishop blocks a rook exchange and attacks the passer."
                                               " The friendly rook can recapture if the bishop is taken.",),
                                              lines=((move, take, back),))
                            yield from rook_attacks_other_bishop(child, move, rook, pawn)
            if not child.is_legal(push):
                continue
            pushed = play(child, push)
            capture = chess.Move(end, front)
            if not pushed.is_legal(capture):
                continue
            for take in pushed.generate_legal_captures(from_mask=chess.BB_SQUARES[end], to_mask=rooks):
                yield Explanation(move, "bishop_attacks_rook_while_covering_passer",
                                  ("The bishop covers the next pawn advance and attacks the rook."
                                   " Advancing immediately would leave the rook en prise.",),
                                  lines=((move, push, take),))
            if (not board.attackers_mask(not us, start) & rooks
                    or exchange_on(play(pushed, capture), front)[0]):
                continue
            if not board.attacks_mask(start) & chess.BB_SQUARES[front]:
                yield Explanation(move, "attacked_bishop_evades_to_stop_outside_passer",
                                  ("Escaping the rook gives the bishop a safe capture"
                                   " against the next advance of the outside passer.",),
                                  lines=((move, push, capture),))
                continue
            # Staying on the diagonal can allow another chase from the
            # same file. The other bishop may cover the rook's new post.
            for rook in chess.scan_forward(board.attackers_mask(not us, start) & rooks):
                post = chess.square(chess.square_file(rook), chess.square_rank(end))
                chase = chess.Move(rook, post)
                if child.is_legal(chase) and not child.is_capture(chase):
                    chased = play(child, chase)
                    if chased.attacks_mask(post) & chess.BB_SQUARES[end] and not exchange_on(chased, post)[0]:
                        yield Explanation(move, "bishop_retreat_allows_another_rook_chase",
                                          ("The bishop keeps control of the advance but the rook"
                                           " can chase it again along a rank.",), lines=((move, chase),))


def rook_attacks_other_bishop(child, interpose, first, passer):
    """Can the other rook reach the passer's rank while attacking the second bishop?"""
    us = child.turn
    first_mask = chess.BB_SQUARES[first]
    partner = child.pieces_mask(chess.BISHOP, not us) & ~chess.BB_SQUARES[interpose.to_square]
    for rook in chess.scan_forward(child.attackers_mask(us, first) & child.rooks):
        between = chess.between(rook, first) & chess.BB_RANKS[chess.square_rank(passer)]
        for shift in child.generate_legal_moves(from_mask=chess.BB_SQUARES[rook], to_mask=between):
            pos = play(child, shift)
            targets = pos.attacks_mask(shift.to_square)
            screen = chess.between(shift.to_square, passer) & pos.occupied
            if (targets & first_mask and targets & partner and screen & partner
                    and not exchange_on(pos, shift.to_square)[0]):
                yield Explanation(interpose, "rook_attacks_second_bishop_in_line_with_passer",
                                  ("One rook attacks the interposing bishop. The other can attack its partner"
                                   " along the rank of the passer while keeping the first rook covered.",),
                                  lines=((interpose, shift),))


@rule(when=bishops_against_rook)
def bishop_eyes_fork(context):
    board = context.board
    us = board.turn
    rooks = board.pieces_mask(chess.ROOK, not us)
    for pawn in passed_pawns(board, not us):
        if not chess.BB_SQUARES[pawn] & EDGE_FILES:
            continue
        for rook in chess.scan_forward(rooks):
            posts = chess.BB_DIAG_ATTACKS[pawn][0] & chess.BB_DIAG_ATTACKS[rook][0] & ~board.occupied
            if not posts:
                continue
            for move in context.query(moves_by(chess.BISHOP, capture=False)):
                end = move.to_square
                child = context.child(move)
                if child.is_check() or context.captures_on_landing(move):
                    continue
                targets = child.attacks_mask(end)
                if targets & chess.BB_SQUARES[pawn] and targets & chess.BB_SQUARES[rook]:
                    continue
                for post in chess.scan_forward(posts & targets):
                    jump = chess.Move(end, post)
                    turn = play(child, chess.Move.null())
                    if not turn.is_legal(jump):
                        continue
                    after = play(turn, jump)
                    targets = after.attacks_mask(post)
                    if targets & chess.BB_SQUARES[pawn] and targets & chess.BB_SQUARES[rook] and not exchange_on(after, post)[0]:
                        yield Explanation(move, "bishop_routes_to_fork_rook_and_outside_passer",
                                          ("The bishop has a safe route to attack a rook and the outside"
                                           " passer together if allowed another move.",),
                                          bindings=(("post", post), ("rook", rook), ("passer", pawn)))
