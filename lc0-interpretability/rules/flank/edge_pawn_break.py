"""The edge pawn can interrupt or undermine a supporting pawn advance."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, capture=False))
def prevent_support(context, moves):
    board = context.board
    us = board.turn
    king = board.king(us)
    for move in moves:
        start, end = move.from_square, move.to_square
        if (chess.square_distance(king, start) != 1 or abs(end - start) != 16
                or context.captures_on_landing(move)):
            continue
        child = context.child(move)
        if child.is_attacked_by(not us, start):
            continue
        for push in child.generate_legal_moves(from_mask=child.pawns, to_mask=child.attacks_mask(end)):
            if child.is_capture(push) or abs(push.from_square - push.to_square) != 16:
                continue
            pushed = play(child, push)
            support = (pushed.attacks_mask(push.to_square) & board.pieces_mask(chess.PAWN, not us)
                       & ~EDGE_FILES)
            take = chess.Move(end, push.to_square)
            if not support or not pushed.is_legal(take) or exchange_on(play(pushed, take), take.to_square)[0]:
                continue
            yield Explanation(move, "edge_pawn_makes_flight_preventing_support_for_advanced_pawn",
                              ("The edge pawn makes space beside the king and can take the pawn"
                               " that would support an advanced enemy pawn.",),
                              bindings=(("advanced", chess.lsb(support)),), lines=((move, push, take),))


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, capture=False))
def undermine_support(context, moves):
    board = context.board
    us = board.turn
    if board.queens or not board.pieces_mask(chess.KNIGHT, us):
        return
    for move in moves:
        end = move.to_square
        child = context.child(move)
        for base in chess.scan_forward(child.attacks_mask(end) & board.pieces_mask(chess.PAWN, not us)):
            chain = board.attacks_mask(base) & board.pieces_mask(chess.PAWN, not us) & ~EDGE_FILES
            for advanced in chess.scan_forward(chain):
                knights = board.attackers_mask(us, advanced) & board.knights
                if not knights:
                    continue
                # One defense reinforces the base. Another accepts the pawn
                # and gives up the base's protection of the advanced pawn.
                take = chess.Move(base, end)
                if not child.is_legal(take):
                    continue
                taken = play(child, take)
                lines = []
                for raid in taken.generate_legal_captures(from_mask=knights, to_mask=chess.BB_SQUARES[advanced]):
                    # If the rook's line is still open, it can take this knight.
                    _, reply = exchange_on(play(taken, raid), advanced)
                    lines.append((move, take, raid, *reply))
                if not lines:
                    continue
                for cover in child.generate_legal_moves(from_mask=child.pawns & EDGE_FILES,
                                                        to_mask=chess.BB_PAWN_ATTACKS[us][base]):
                    if child.is_capture(cover):
                        continue
                    defended = play(child, cover)
                    attack = chess.Move(end, base)
                    if not defended.is_legal(attack):
                        continue
                    back = chess.Move(cover.to_square, base)
                    if play(defended, attack).is_legal(back):
                        yield Explanation(move, "edge_pawn_attacks_base_of_chain_under_knight_pressure",
                                          ("The edge pawn challenges the base of a chain attacked by a knight."
                                           " The defender can reinforce the base with its edge pawn. Capturing"
                                           " instead gives the knight a chance to take the advanced pawn.",),
                                          lines=((move, cover, attack, back), *lines))


def break_squares(board, us):
    """A pawn can advance to attack a bishop and be taken by an edge pawn."""
    edge = board.pieces_mask(chess.PAWN, not us) & EDGE_FILES
    bishops = board.pieces_mask(chess.BISHOP, not us)
    if not edge or not bishops:
        return
    for pawn in chess.scan_forward(board.pieces_mask(chess.PAWN, us) & (chess.BB_FILE_B | chess.BB_FILE_G)):
        post = pawn + (8 if us else -8)
        targets = chess.BB_PAWN_ATTACKS[us][post]
        if targets & edge and targets & bishops and not board.piece_at(post):
            yield pawn, post, chess.lsb(targets & edge)


@rule(moves=moves_by(chess.PAWN, capture=False))
def prepare_or_play_break(context, moves):
    board = context.board
    us = board.turn
    if board.queens:
        return
    for pawn, post, enemy in break_squares(board, us):
        push = chess.Move(pawn, post)
        if push not in moves:
            continue
        take = chess.Move(enemy, post)
        pushed = context.child(push)
        if not pushed.is_legal(take):
            continue
        for advance in moves:
            if (not chess.BB_SQUARES[advance.to_square] & EDGE_FILES
                    or not chess.BB_PAWN_ATTACKS[us][advance.to_square] & chess.BB_SQUARES[post]
                    or exchange_on(context.child(advance), advance.to_square)[0]):
                continue
            # Verify the recapture even if the opponent makes no defensive move.
            child = context.child(advance)
            if child.is_check():
                continue
            ready = play(child, chess.Move.null())
            if not ready.is_legal(push):
                continue
            attack = play(ready, push)
            back = chess.Move(advance.to_square, post)
            if attack.is_legal(take) and play(attack, take).is_legal(back):
                replies = tuple((advance, reply, recapture)
                                for reply in context.captures_on_landing(advance)
                                for recapture in play(child, reply).generate_legal_captures(
                                    to_mask=chess.BB_SQUARES[advance.to_square]))
                yield Explanation(advance, "edge_pawn_prepares_supported_break_against_bishop",
                                  ("The edge pawn prepares a pawn advance against a bishop."
                                   " It can recapture if the other edge pawn takes.",),
                                  bindings=(("break", post),), lines=replies or ((advance,),))
        after = play(pushed, take)
        for back in after.generate_legal_captures(from_mask=after.pawns & EDGE_FILES, to_mask=chess.BB_SQUARES[post]):
            yield Explanation(push, "pawn_chases_bishop_with_edge_pawn_recapture",
                              ("The pawn attacks a bishop and has an edge pawn ready to recapture.",),
                              lines=((push, take, back),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def retreat_keeping_break(context, moves):
    board = context.board
    us = board.turn
    if board.queens:
        return
    for pawn, post, _ in break_squares(board, us):
        cover = board.attackers_mask(us, post)
        if not (cover & EDGE_FILES & board.pawns and cover & board.knights):
            continue
        for move in moves:
            if (not chess.BB_SQUARES[move.from_square] & cover
                    or not board.attackers_mask(not us, move.from_square) & board.pawns
                    or context.captures_on_landing(move)):
                continue
            child = context.child(move)
            if child.attacks_mask(move.to_square) & chess.BB_SQUARES[post]:
                yield Explanation(move, "bishop_escapes_pawn_keeping_support_for_break",
                                  ("The bishop leaves the pawn attack while keeping the break square"
                                   " covered alongside a knight and edge pawn.",),
                                  bindings=(("pawn", pawn), ("break", post)), lines=((move,),))
