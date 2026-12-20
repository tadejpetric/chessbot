"""Challenging a knight outpost and preparing for exchanges on the neighboring file."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, moves_by
from ..registry import rule


def supported_outposts(board):
    """Enemy central knight secured by an opposing pawn in a locked pair."""
    us = board.turn
    for knight in chess.scan_forward(board.pieces_mask(chess.KNIGHT, not us) & CENTER):
        guards = board.attackers_mask(not us, knight) & board.pawns
        for pawn in chess.scan_forward(guards):
            front = pawn + (-8 if us else 8)
            if board.piece_at(front) == chess.Piece(chess.PAWN, us):
                yield knight, pawn


@rule()
def pressure_on_outpost(context):
    board = context.board
    us = board.turn
    bishops = board.pieces_mask(chess.BISHOP, us)
    for knight, guard in supported_outposts(board):
        jumps = board.attacks_mask(knight)
        for move in context.query(moves_by(chess.BISHOP, capture=False)):
            child = context.child(move)
            if (not child.attacks_mask(move.to_square) & chess.BB_SQUARES[knight]
                    or context.captures_on_landing(move)):
                continue
            # Preserve the other bishop's exchange against the queen's
            # diagonal. It can still be recovered with a knight.
            other = bishops & ~chess.BB_SQUARES[move.from_square]
            for take in child.generate_legal_captures(from_mask=child.bishops, to_mask=other):
                if not board.attackers_mask(not us, take.from_square) & board.queens:
                    continue
                reply = play(child, take)
                for back in reply.generate_legal_captures(from_mask=reply.knights,
                                                           to_mask=chess.BB_SQUARES[take.to_square]):
                    yield Explanation(move, "bishop_attacks_outpost_keeping_other_bishop_exchange",
                                      ("The bishop attacks a pawn-supported central knight."
                                       " The other bishop still contests a queen-backed bishop"
                                       " and a knight can recapture.",),
                                      bindings=(("outpost", knight), ("guard", guard)),
                                      lines=((move, take, back),))

        for move in context.query(moves_by(chess.QUEEN, from_mask=chess.BB_BACKRANKS, capture=False)):
            child = context.child(move)
            attacks = child.attacks_mask(move.to_square)
            block = guard + (-8 if us else 8)
            if (not attacks & chess.BB_SQUARES[knight] or not attacks & chess.BB_SQUARES[block]
                    or context.captures_on_landing(move) or child.is_check()):
                continue
            ready = play(child, chess.Move.null())
            for jump in ready.generate_legal_moves(from_mask=ready.knights & chess.BB_BACKRANKS,
                                                   to_mask=attacks & jumps):
                if not board.is_legal(jump) or board.is_capture(jump):
                    continue
                end = jump.to_square
                if not (chess.BB_KNIGHT_ATTACKS[end] & chess.BB_SQUARES[guard]
                        and exchange_on(context.child(jump), end)[0]):
                    continue
                take = chess.Move(knight, end)
                jumped = play(ready, jump)
                if jumped.is_legal(take) and play(jumped, take).is_legal(chess.Move(move.to_square, end)):
                    yield Explanation(move, "queen_attacks_outpost_and_covers_knight_development_against_guard",
                                      ("The queen guards its pawn, attacks the central knight and prepares to recapture"
                                       " when our knight develops against its pawn guard.",),
                                      bindings=(("outpost", knight), ("entry", end)),
                                      lines=((move,), (jump, take)))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_RANK_2 | chess.BB_RANK_7, capture=False))
def prepare_for_queen_chase(context, moves):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.QUEEN, us):
        return
    for move in moves:
        if abs(move.to_square - move.from_square) != 8:
            continue
        bishops = board.attackers_mask(us, move.from_square) & board.bishops & chess.BB_BACKRANKS
        if not bishops or context.captures_on_landing(move):
            continue
        child = context.child(move)
        for chase in child.generate_legal_moves(from_mask=child.pawns, to_mask=chess.BB_PAWN_ATTACKS[us][move.to_square]):
            if child.is_capture(chase) or not chess.BB_PAWN_ATTACKS[not us][chase.to_square] & board.pieces_mask(chess.QUEEN, us):
                continue
            attacked = play(child, chase)
            back = chess.Move(move.to_square, chase.to_square)
            if attacked.is_legal(back):
                yield Explanation(move, "pawn_opens_bishop_and_can_capture_queen_chasing_pawn",
                                  ("The pawn opens a bishop diagonal and can capture a pawn"
                                   " advancing to attack the queen.",),
                                  bindings=(("bishop", chess.lsb(bishops)),), lines=((move, chase, back),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False))
def bishop_unblocks_rook_behind_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        file = chess.BB_FILES[chess.square_file(move.from_square)]
        queens = file & board.pieces_mask(chess.QUEEN, not us)
        knights = file & board.pieces_mask(chess.KNIGHT, us)
        if not queens or not knights or file & board.pieces_mask(chess.PAWN, us):
            continue
        child = context.child(move)
        if not child.attacks_mask(move.to_square) & knights or context.captures_on_landing(move):
            continue
        for knight in chess.scan_forward(knights):
            if not any(chess.between(move.from_square, queen) & chess.BB_SQUARES[knight]
                       for queen in chess.scan_forward(queens)):
                continue
            ready = play(child, chess.Move.null())
            for step in ready.generate_legal_moves(from_mask=ready.rooks, to_mask=chess.BB_SQUARES[move.from_square]):
                if play(ready, step).attacks_mask(step.to_square) & chess.BB_SQUARES[knight]:
                    yield Explanation(move, "bishop_covers_knight_and_opens_rook_file_toward_queen",
                                      ("The bishop covers its knight and clears a square for a rook"
                                       " behind it on the opposing queen's file.",),
                                      bindings=(("knight", knight), ("rook", step.from_square)), lines=((move,),))


@rule(moves=moves_by(chess.ROOK, from_mask=chess.BB_BACKRANKS, to_mask=chess.BB_BACKRANKS, capture=False))
def rook_on_locked_file(context, moves):
    board = context.board
    us = board.turn
    king = board.king(us)
    if king is None:
        return
    for move in moves:
        file = chess.BB_FILES[chess.square_file(move.to_square)]
        targets = file & board.pieces_mask(chess.QUEEN, not us)
        if not targets or context.captures_on_landing(move):
            continue
        others = board.pieces_mask(chess.ROOK, us) & ~chess.BB_SQUARES[move.from_square]
        if not others & chess.BB_KING_ATTACKS[king]:
            continue
        for queen in chess.scan_forward(targets):
            screens = chess.between(move.to_square, queen) & board.occupied
            if (screens.bit_count() != 2 or screens & ~board.pawns
                    or not screens & board.occupied_co[us] or not screens & board.occupied_co[not us]):
                continue
            own = chess.lsb(screens & board.occupied_co[us])
            other = chess.lsb(screens & board.occupied_co[not us])
            if abs(own - other) != 8:
                continue
            for take in context.query(moves_by(chess.PAWN, target=chess.PAWN)):
                if take.to_square != other:
                    continue
                for back in context.captures_on_landing(take):
                    if board.piece_type_at(back.from_square) == chess.PAWN:
                        yield Explanation(move, "rook_lines_up_with_queen_behind_contested_pawn_pair",
                                          ("The rook faces the queen through two locked pawns."
                                           " We can exchange on the file while leaving the other rook beside the king.",),
                                          bindings=(("queen", queen),), lines=((move,), (take, back)))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False))
def bishop_reroutes_around_chain(context, moves):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    enemy = board.pieces_mask(chess.KNIGHT, not us)
    for move in moves:
        if not (board.attackers_mask(us, move.from_square) & board.rooks
                and board.attacks_mask(move.from_square) & own and enemy):
            continue
        child = context.child(move)
        if (not child.attacks_mask(move.to_square) & board.pieces_mask(chess.KNIGHT, us)
                or child.is_check() or context.captures_on_landing(move)):
            continue
        ready = play(child, chess.Move.null())
        for back in ready.generate_legal_moves(from_mask=chess.BB_SQUARES[move.to_square],
                                                to_mask=chess.BB_BACKRANKS & ~chess.BB_SQUARES[move.from_square]):
            if ready.is_capture(back):
                continue
            retreated = play(ready, back)
            if retreated.is_check() or exchange_on(retreated, back.to_square)[0]:
                continue
            routed = play(retreated, chess.Move.null())
            for step in routed.generate_legal_moves(from_mask=chess.BB_SQUARES[back.to_square]):
                if routed.is_capture(step) or not chess.between(back.to_square, step.to_square):
                    continue
                after = play(routed, step)
                if (not after.attacks_mask(step.to_square) & enemy
                        or exchange_on(after, step.to_square)[0]
                        or board.is_legal(chess.Move(move.from_square, step.to_square))):
                    continue
                yield Explanation(move, "bishop_defends_knight_with_route_around_pawns_to_attack_other_knight",
                                  ("A bishop held in by its pawns develops to defend a knight."
                                   " It has a route via the back rank to attack the opposing knight.",),
                                  bindings=(("via", back.to_square), ("post", step.to_square)), lines=((move,),))
