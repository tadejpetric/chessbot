"""When an attacked bishop can wait while a pawn attacks a knight."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, material_gain, play
from ..queries import moves_by
from ..registry import rule


def recover_on_both_squares(board, take, bishop):
    """After losing a bishop, take the knight, then recover the bishop's capturer.

    Check every immediate recapture of the pawn, allowing a local exchange
    on the bishop's old square. Other intervening moves are outside this line.
    """
    child = play(board, take)
    lines = []
    for back in child.generate_legal_captures(to_mask=chess.BB_SQUARES[take.to_square]):
        after = play(child, back)
        gain, recovery = exchange_on(after, bishop)
        if gain < material_gain(child, back):
            return ()
        lines.append((take, back, *recovery))
    return tuple(lines)


def counterattack_lines(child, pawn, knight, attack):
    """Find a material response to each reply within the local exchanges."""
    lines = []
    for reply in child.legal_moves:
        after = play(child, reply)
        if reply == attack:
            take = chess.Move(pawn, knight)
            if not after.is_legal(take):
                return ()
            recovery = recover_on_both_squares(after, take, attack.to_square)
            if not recovery:
                return ()
            lines.extend((reply, *line) for line in recovery)
            continue
        target = reply.to_square if reply.from_square == knight else knight
        for square in (target, attack.from_square):
            if after.color_at(square) != child.turn:
                continue
            gain, response = exchange_on(after, square)
            if gain > material_gain(child, reply):
                lines.append((reply, *response))
                break
        else:
            return ()
    return tuple(lines)


@rule(moves=moves_by(chess.PAWN, capture=False))
def counterattack_knight_instead_of_retreating(context, moves):
    board = context.board
    us = board.turn
    knights = board.pieces_mask(chess.KNIGHT, not us)
    if not knights or not board.pieces_mask(chess.BISHOP, us):
        return
    for move in moves:
        end = move.to_square
        targets = chess.BB_PAWN_ATTACKS[us][end] & knights
        if not targets:
            continue
        child = context.child(move)
        for attack in child.generate_legal_captures(from_mask=child.pawns, to_mask=child.bishops):
            bishop = attack.to_square
            if (not board.attackers_mask(us, bishop) & board.knights
                    or not board.attacks_mask(bishop) & chess.BB_SQUARES[attack.from_square]):
                continue
            for knight in chess.scan_forward(targets):
                if lines := counterattack_lines(child, end, knight, attack):
                    yield Explanation(move, "pawn_counterattack_on_knight_recovers_material_after_bishop_loss",
                                      ("The pawn attacks a knight while a pawn threatens the bishop."
                                       " Taking the bishop allows a knight capture and recovery of the attacking pawn"
                                       " after any immediate recapture. Other replies permit a favorable local exchange.",),
                                      bindings=(("bishop", bishop), ("knight", knight)),
                                      lines=tuple((move, *line) for line in lines))


@rule(moves=moves_by(chess.PAWN, target=chess.KNIGHT))
def take_knight_before_recovering_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        for pawn in chess.scan_forward(board.pieces_mask(chess.PAWN, not us)
                                       & chess.BB_RANKS[chess.square_rank(move.to_square)]):
            if (chess.square_distance(pawn, move.to_square) == 1
                    and board.attackers_mask(us, pawn) & board.knights):
                if lines := recover_on_both_squares(board, move, pawn):
                    yield Explanation(move, "pawn_takes_knight_before_recovering_adjacent_pawn",
                                      ("The pawn takes a knight. After each immediate recapture,"
                                       " the adjacent pawn can still be won in a local exchange.",),
                                      bindings=(("pawn", pawn),), lines=lines)
