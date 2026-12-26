"""Bishop routes for stopping outside passers and supporting a pawn race."""

import chess

from .core import Explanation
from .geometry import exchange_on, play
from .queries import CENTER, EDGE_FILES, moves_by, passed_pawns
from .registry import rule


def bishops_without_heavy_pieces(context):
    board = context.board
    return (board.bishops & board.occupied_co[board.turn] and not (board.rooks | board.queens))


@rule(when=bishops_without_heavy_pieces)
def stop_outside_passer(context):
    board = context.board
    us = board.turn
    step = -8 if us else 8
    for pawn in passed_pawns(board, not us):
        if not chess.BB_SQUARES[pawn] & EDGE_FILES:
            continue
        distance = chess.square_rank(pawn) if us else 7 - chess.square_rank(pawn)
        if distance not in (2, 3) or board.piece_at(pawn + step):
            continue
        push = chess.Move(pawn, pawn + step)
        target = chess.BB_SQUARES[push.to_square]
        for move in context.query(moves_by(chess.BISHOP, capture=False)):
            end = move.to_square
            child = context.child(move)
            if child.is_check() or exchange_on(child, end)[0]:
                continue
            if end == push.to_square:
                covered = child.attacks_mask(end) & board.pieces_mask(chess.PAWN, us)
                for other in chess.scan_forward(covered):
                    if board.attackers_mask(not us, other) & board.kings:
                        yield Explanation(move, "bishop_blocks_edge_passer_and_backs_king_target",
                                          ("The bishop blockades the outside passer while protecting"
                                           " a pawn attacked by the enemy king.",),
                                          bindings=(("blocked", pawn), ("defended", other)))
                continue
            if not child.is_legal(push):
                continue
            pushed = play(child, push)
            capture = chess.Move(end, push.to_square)
            if (distance == 2 and child.attacks_mask(end) & target
                    and not board.attacks_mask(move.from_square) & target
                    and pushed.is_legal(capture) and not exchange_on(play(pushed, capture), push.to_square)[0]):
                yield Explanation(move, "bishop_can_take_edge_passer_on_seventh",
                                  ("The bishop arrives in time to take the outside pawn safely"
                                   " if it advances to the seventh rank.",), lines=((move, push, capture),))
            if distance == 3 and child.attacks_mask(end) & chess.BB_SQUARES[pawn]:
                seventh = pawn + 2 * step
                for route in pushed.generate_legal_moves(from_mask=chess.BB_SQUARES[end],
                                                          to_mask=chess.BB_DIAG_ATTACKS[seventh][0]):
                    after = play(pushed, route)
                    if after.attacks_mask(route.to_square) & chess.BB_SQUARES[seventh] and not exchange_on(after, route.to_square)[0]:
                        yield Explanation(move, "bishop_attacks_outside_passer_with_route_to_seventh",
                                          ("The bishop attacks the passed pawn and can switch diagonals"
                                           " to cover its next advance.",), lines=((move, push, route),))
                        break


@rule(when=bishops_without_heavy_pieces)
def adjacent_passers(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    enemy = board.pieces_mask(chess.PAWN, not us)
    for move in context.query(moves_by(chess.PAWN, capture=False)):
        start, end = move.from_square, move.to_square
        if exchange_on(context.child(move), end)[0]:
            continue
        dest = chess.BB_SQUARES[end]
        if dest & EDGE_FILES and start in context.query(our_passers):
            if board.attackers_mask(us, start) & own and context.query(their_passers):
                yield Explanation(move, "advance_outside_passer_from_pawn_cover_in_race",
                                  ("A passed edge pawn leaves pawn cover to race"
                                   " against an opposing passed pawn.",))
        if (dest & CENTER and chess.BB_PAWN_ATTACKS[us][end] & own and
                board.attackers_mask(us, end) & board.kings):
            yield Explanation(move, "king_backed_central_advance_supports_advanced_pawn",
                              ("The king backs the center pawn's advance to protect another pawn.",))
        if start not in context.query(our_passers):
            continue
        if (dest & (chess.BB_RANK_4 if us else chess.BB_RANK_5)
                and own & chess.BB_KING_ATTACKS[end] & chess.BB_RANKS[chess.square_rank(end)]):
            yield Explanation(move, "join_passed_pawns_on_fourth_in_bishop_ending",
                              ("The advance puts a passed pawn abreast of a friendly pawn on the fourth rank.",))
        if board.attackers_mask(us, end) & own and not enemy & chess.BB_FILES[chess.square_file(end)]:
            yield Explanation(move, "passed_pawn_advance_under_pawn_cover_in_bishop_ending",
                              ("The passer advances on a clear pawn file under pawn protection.",))


def our_passers(context):
    return passed_pawns(context.board, context.board.turn)


def their_passers(context):
    return passed_pawns(context.board, not context.board.turn)


@rule(when=bishops_without_heavy_pieces)
def protect_bishop_pair(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.BISHOP, us)
    enemies = board.pieces_mask(chess.KNIGHT, not us)
    if own.bit_count() < 2 or not enemies:
        return
    for move in context.query(moves_by(chess.BISHOP, capture=False)):
        start, end = move.from_square, move.to_square
        if not board.is_attacked_by(not us, start) or context.captures_on_landing(move):
            continue
        child = context.child(move)
        for bishop in chess.scan_forward(own & ~chess.BB_SQUARES[start]):
            entries = child.attacks_mask(end) & chess.BB_KNIGHT_ATTACKS[bishop] & ~board.occupied
            for jump in child.generate_legal_moves(from_mask=enemies, to_mask=entries):
                take = chess.Move(end, jump.to_square)
                if play(child, jump).is_legal(take):
                    yield Explanation(move, "bishop_escapes_while_covering_knight_attack_on_partner",
                                      ("The attacked bishop retreats to a square where it can take"
                                       " a knight jumping towards the other bishop.",),
                                      lines=((move, jump, take),))


@rule(when=bishops_without_heavy_pieces)
def bishop_targets_pawn_screen(context):
    board = context.board
    us = board.turn
    knights = board.pieces_mask(chess.KNIGHT, not us)
    pawns = board.pieces_mask(chess.PAWN, not us)
    if not knights:
        return
    for move in context.query(moves_by(chess.BISHOP, capture=False)):
        end = move.to_square
        if context.captures_on_landing(move):
            continue
        child = context.child(move)
        for knight in chess.scan_forward(knights & chess.BB_DIAG_ATTACKS[end][0]):
            between = chess.between(end, knight) & child.occupied
            if between.bit_count() == 1 and between & pawns:
                yield Explanation(move, "bishop_aims_through_pawn_at_knight",
                                  ("The bishop attacks a pawn screening an opposing knight on the same diagonal.",),
                                  bindings=(("pawn", chess.lsb(between)), ("knight", knight)))


@rule(when=bishops_without_heavy_pieces)
def knight_returns_from_corner(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    for move in context.query(moves_by(chess.KNIGHT, from_mask=chess.BB_CORNERS, capture=False)):
        start, end = move.from_square, move.to_square
        bishops = board.attackers_mask(not us, start) & board.bishops
        counters = chess.BB_KNIGHT_ATTACKS[end] & bishops
        if not counters or context.captures_on_landing(move):
            continue
        for target in chess.scan_forward(chess.BB_KNIGHT_ATTACKS[end] & ~board.occupied):
            if (board.attackers_mask(not us, target) & counters and board.attackers_mask(us, target) & own):
                yield Explanation(move, "knight_counterattacks_corner_chaser_and_contests_pawn_square",
                                  ("The knight attacks the bishop that chased it from the corner."
                                   " It also covers a square controlled by the bishop and a friendly pawn.",),
                                  bindings=(("bishop", chess.lsb(counters)), ("contested", target)))


@rule(moves=moves_by(chess.BISHOP, to_mask=EDGE_FILES, capture=False))
def restrain_connected_pawns(context, moves):
    board = context.board
    us = board.turn
    if board.queens:
        return
    enemy = board.pieces_mask(chess.PAWN, not us)
    step = -8 if us else 8
    for move in moves:
        end = move.to_square
        blocked = end - step
        if not (0 <= blocked < 64 and chess.BB_SQUARES[blocked] & enemy):
            continue
        child = context.child(move)
        if context.captures_on_landing(move):
            continue
        for push in child.generate_legal_moves(from_mask=enemy, to_mask=chess.BB_KING_ATTACKS[blocked]):
            target = push.to_square
            if child.is_capture(push) or not chess.BB_PAWN_ATTACKS[not us][target] & enemy:
                continue
            take = chess.Move(end, target)
            if play(child, push).is_legal(take):
                yield Explanation(move, "bishop_blocks_edge_and_can_take_neighbor_supporting_pawn",
                                  ("The bishop blockades the edge pawn and can take the adjacent pawn"
                                   " if it advances to support a third pawn.",),
                                  lines=((move, push, take),))
