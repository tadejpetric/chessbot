"""Chasing the enemy king away from a bishop after a rook retreat."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by
from ..registry import rule


def release_guard(board, knight, rook, bishop):
    """Can a second check fork the bishop and drive the king off its defense?"""
    king = board.king(not board.turn)
    posts = chess.BB_KNIGHT_ATTACKS[king] & chess.BB_KNIGHT_ATTACKS[bishop]
    for check in board.generate_legal_moves(from_mask=chess.BB_SQUARES[knight], to_mask=posts):
        child = play(board, check)
        if exchange_on(child, rook)[0]:
            continue
        take = chess.Move(rook, bishop)
        for escape in child.generate_legal_moves(from_mask=child.kings):
            if chess.square_distance(escape.to_square, bishop) == 1 or child.is_capture(escape):
                continue
            after = play(child, escape)
            if after.is_legal(take) and not exchange_on(play(after, take), bishop)[0]:
                yield check, escape, take


def chase_after_countercapture(board, rook, bishop):
    """If the opponent takes our bishop, there can be two knight checks in reply."""
    victims = board.pieces_mask(chess.BISHOP, not board.turn)
    for capture in board.generate_legal_captures(from_mask=board.pawns, to_mask=victims):
        after = play(board, capture)
        for back in after.generate_legal_captures(from_mask=after.knights, to_mask=chess.BB_SQUARES[capture.to_square]):
            if not after.gives_check(back):
                continue
            checked = play(after, back)
            for reply in checked.generate_legal_moves(from_mask=checked.kings):
                if chess.square_distance(reply.to_square, bishop) != 1:
                    continue
                for line in release_guard(play(checked, reply), back.to_square, rook, bishop):
                    yield capture, back, reply, *line


@rule(moves=moves_by(chess.ROOK, capture=False))
def step_out_of_king_reach(context, moves):
    board = context.board
    us = board.turn
    if board.queens or not board.pieces_mask(chess.KNIGHT, us):
        return
    nearby = chess.BB_KING_ATTACKS[board.king(not us)]
    bishops = nearby & board.pieces_mask(chess.BISHOP, not us)
    if not bishops:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        if not nearby & chess.BB_SQUARES[start] or context.captures_on_landing(move):
            continue
        child = context.child(move)
        for bishop in chess.scan_forward(bishops & board.attacks_mask(start) & child.attacks_mask(end)):
            lines = tuple((move, *line) for line in chase_after_countercapture(child, end, bishop))
            if lines:
                yield Explanation(move, "rook_retreat_keeps_bishop_target_through_knight_checks",
                                  ("The rook steps away from the king while keeping the bishop in view."
                                   " A pawn capture of our bishop can allow two knight checks. The rook"
                                   " stays out of reach and can take the bishop if its king leaves.",),
                                  lines=lines)


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN))
def counterattack_bishop(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        guards = board.attackers_mask(us, end)
        threatened = board.attacks_mask(end) & board.pieces_mask(chess.BISHOP, us)
        if not threatened & guards or not guards & board.knights:
            continue
        attacked = chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.BISHOP, not us)
        if not attacked or exchange_on(context.child(move), end)[0] > 1:
            continue
        for back in context.captures_on_landing(move):
            if board.piece_type_at(back.from_square) != chess.PAWN:
                continue
            after = play(context.child(move), back)
            for take in after.generate_legal_captures(from_mask=threatened, to_mask=chess.BB_SQUARES[end]):
                taken = play(after, take)
                for retake in taken.generate_legal_captures(from_mask=attacked, to_mask=chess.BB_SQUARES[end]):
                    traded = play(taken, retake)
                    if traded.attackers_mask(us, end) & traded.knights:
                        yield Explanation(move, "pawn_saves_bishop_and_starts_knight_backed_bishop_exchange",
                                          ("The pawn removes a threat to the bishop and attacks the opposing"
                                           " bishop. After a pawn recapture the bishops can exchange on a"
                                           " square covered by the knight.",),
                                          lines=((move, back, take, retake),))
