"""Chasing a bishop between the center and the king's shelter."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, capture=False))
def drive_bishop_from_castled_knight(context, moves):
    board = context.board
    us = board.turn
    king = board.king(us)
    if king is None or not chess.BB_SQUARES[king] & chess.BB_BACKRANKS:
        return
    knights = chess.BB_KNIGHT_ATTACKS[king] & board.pieces_mask(chess.KNIGHT, us)
    for move in moves:
        if not chess.BB_KING_ATTACKS[king] & chess.BB_SQUARES[move.from_square]:
            continue
        targets = chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.BISHOP, not us)
        for bishop in chess.scan_forward(targets):
            if board.attacks_mask(bishop) & knights and not exchange_on(context.child(move), move.to_square)[0]:
                if (board.attackers_mask(not us, move.from_square) & board.queens
                        and not context.child(move).attackers_mask(not us, move.to_square) & board.queens):
                    yield Explanation(move, "shelter_pawn_evades_queen_while_chasing_bishop",
                                      ("The attacked pawn steps off the queen's diagonal and chases a bishop away from the knight.",),
                                      bindings=(("bishop", bishop),))
                yield Explanation(move, "shelter_pawn_chases_bishop_attacking_kings_knight",
                                  ("A pawn beside the king challenges the bishop attacking the nearby knight.",),
                                  bindings=(("bishop", bishop), ("knight", chess.lsb(board.attacks_mask(bishop) & knights))))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def chased_bishop_seeks_center(context, moves):
    board = context.board
    us = board.turn
    king = board.king(not us)
    if king is None:
        return
    shelter = chess.BB_KING_ATTACKS[king] & board.pieces_mask(chess.PAWN, not us)
    if not shelter:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        attackers = board.attackers_mask(not us, start)
        if not attackers & (board.pawns | board.knights):
            continue
        child = context.child(move)
        if exchange_on(child, end)[0]:
            continue
        if attackers & board.pawns and board.attackers_mask(us, end) & board.pawns:
            for post in chess.scan_forward(child.attacks_mask(end) & CENTER & ~child.occupied):
                if not child.attackers_mask(us, post) & board.knights:
                    continue
                for chase in child.generate_legal_moves(from_mask=child.knights, to_mask=chess.BB_KNIGHT_ATTACKS[end]):
                    after = play(child, chase)
                    step = chess.Move(end, post)
                    if not after.is_legal(step):
                        continue
                    final = play(after, step)
                    targets = final.attacks_mask(post) & shelter
                    if not targets or exchange_on(final, post)[0]:
                        continue
                    if not chess.between(post, chess.lsb(targets)) & chess.BB_SQUARES[chase.from_square]:
                        continue
                    yield Explanation(move, "bishop_escapes_pawn_with_route_to_knight_guarded_center",
                                      ("The bishop finds pawn cover. A knight chase clears its next diagonal to the king's shelter.",),
                                      bindings=(("post", post),), lines=((move, chase, step),))
        if (attackers & board.knights and CENTER & chess.BB_SQUARES[end]
                and board.attackers_mask(us, end) & board.knights and child.attacks_mask(end) & shelter):
            yield Explanation(move, "bishop_evades_knight_to_attack_shelter_from_supported_center",
                              ("The bishop escapes the knight and attacks the king's shelter from a knight-supported center square.",),
                              bindings=(("pawn", chess.lsb(child.attacks_mask(end) & shelter)),))


def shelter_pawn_captures(board, target):
    king = board.king(board.turn)
    if king is None:
        return ()
    origins = board.pawns & chess.BB_KING_ATTACKS[king]
    return tuple(board.generate_legal_captures(from_mask=origins, to_mask=chess.BB_SQUARES[target]))


@rule(moves=moves_by(chess.KNIGHT, from_mask=EDGE_FILES, target=chess.BISHOP))
def exchange_rim_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        child = context.child(move)
        replies = shelter_pawn_captures(child, move.to_square)
        file = chess.BB_FILES[chess.square_file(move.to_square)]
        if (len(replies) == 2 and len(context.captures_on_landing(move)) == 2
                and file & board.pieces_mask(chess.PAWN, not us)):
            yield Explanation(move, "rim_knight_trades_bishop_doubling_shelter_pawns",
                              ("The rim knight takes a bishop. Both recaptures double pawns near the king.",),
                              lines=tuple((move, reply) for reply in replies))


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, target=chess.KNIGHT))
def take_inward_preserving_inner_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        backs = shelter_pawn_captures(board, end)
        if move not in backs or len(backs) != 2:
            continue
        other = next(m for m in backs if m != move)
        file = chess.BB_FILES[chess.square_file(other.from_square)]
        if board.pieces_mask(chess.ROOK, us) & file & chess.BB_BACKRANKS:
            yield Explanation(move, "outer_pawn_takes_knight_preserving_pawn_in_front_of_castled_rook",
                              ("Both shelter pawns can take. The outside pawn keeps the inner pawn in front of its rook.",),
                              lines=((move,), (other,)))
