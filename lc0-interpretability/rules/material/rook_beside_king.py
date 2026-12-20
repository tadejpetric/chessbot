"""When a rook sits next to the opposing king, its defender can be tied down."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by
from ..registry import rule


def contested_rooks(board, color):
    king = board.king(not color)
    if king is not None:
        return board.pieces_mask(chess.ROOK, color) & chess.BB_KING_ATTACKS[king]
    return 0


@rule(moves=moves_by(chess.KING, from_mask=chess.BB_BACKRANKS, to_mask=chess.BB_BACKRANKS, capture=False))
def king_attacks_loose_rook(context, moves):
    board = context.board
    us = board.turn
    enemy = board.pieces_mask(chess.ROOK, not us)
    for move in moves:
        if board.is_castling(move):
            continue
        child = context.child(move)
        attacks = chess.BB_KING_ATTACKS[move.to_square]
        shelter = attacks & board.pieces_mask(chess.PAWN, us)
        for rook in chess.scan_forward(attacks & enemy):
            if (shelter & board.attacks_mask(rook) and not child.is_attacked_by(not us, rook)
                    and not chess.BB_KING_ATTACKS[move.from_square] & chess.BB_SQUARES[rook]):
                yield Explanation(move, "king_approaches_loose_rook_while_guarding_attacked_pawn",
                                  ("The king can attack the loose rook and guard a pawn along its rank.",),
                                  bindings=(("rook", rook), ("pawn", chess.lsb(shelter & board.attacks_mask(rook)))),
                                  lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_joins_king_against_rook(context, moves):
    board = context.board
    us = board.turn
    enemy = contested_rooks(board, not us)
    for rook in chess.scan_forward(enemy):
        if not board.attackers_mask(not us, rook) & board.queens or exchange_on(board, rook)[0]:
            continue
        for move in moves:
            child = context.child(move)
            if child.is_check() or not child.attacks_mask(move.to_square) & chess.BB_SQUARES[rook] or context.captures_on_landing(move):
                continue
            # Verify the recapture sequence if the rook is left in place.
            ready = play(child, chess.Move.null())
            gain, line = exchange_on(ready, rook)
            if (gain and len(line) >= 3 and line[0].from_square == move.to_square
                    and line[2].from_square == board.king(us)):
                yield Explanation(move, "queen_joins_king_against_queen_defended_rook",
                                  ("The queen adds a second attack on the rook next to the king."
                                   " If the defending queen trades, our king can recapture.",),
                                  bindings=(("rook", rook),), lines=((move,),))


def rook_first_lines(board, rook, take):
    """The queen could take a knight but doing so permits a king capture.

    Look for a check or capture by the rook that draws the same king
    away before the queen takes. The opponent need not accept the offer.
    """
    drop = chess.Move(board.king(not board.turn), rook)
    if not play(board, take).is_legal(drop):
        return
    for offer in board.generate_legal_moves(from_mask=chess.BB_SQUARES[rook]):
        if not board.is_capture(offer) and not board.gives_check(offer):
            continue
        after = play(board, offer)
        accept = chess.Move(drop.from_square, offer.to_square)
        if not after.is_legal(accept):
            continue
        drawn = play(after, accept)
        if drawn.is_legal(take) and not exchange_on(play(drawn, take), take.to_square)[0]:
            yield (offer, accept, take), (take, drop)


def cover_knight_jump(context, move, rook):
    child = context.child(move)
    queen = move.to_square
    jumps = chess.BB_KNIGHT_ATTACKS[rook] & child.attacks_mask(queen)
    lines = []
    for jump in child.generate_legal_moves(from_mask=child.knights, to_mask=jumps):
        forked = play(child, jump)
        take = chess.Move(queen, jump.to_square)
        if not forked.is_legal(take):
            continue
        for offer, direct in rook_first_lines(forked, rook, take):
            lines.append((move, jump, *offer))
            if (move, jump, *direct) not in lines:
                lines.append((move, jump, *direct))
    if lines:
        yield Explanation(move, "queen_covers_knight_jump_with_rook_intermezzo_before_capture",
                          ("The queen maintains its guard of the rook and covers a knight jump attacking it."
                           " Taking the knight directly would let the king take the rook."
                           " The rook can capture or check first, then the queen can take if the king accepts.",),
                          bindings=(("rook", rook),), lines=tuple(lines))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def guard_rook_beside_king(context, moves):
    board = context.board
    us = board.turn
    for rook in chess.scan_forward(contested_rooks(board, us)):
        file = chess.BB_FILES[chess.square_file(rook)]
        for move in moves:
            if not chess.BB_SQUARES[move.to_square] & file:
                continue
            child = context.child(move)
            if (not child.attacks_mask(move.to_square) & chess.BB_SQUARES[rook]
                    or context.captures_on_landing(move) or exchange_on(child, rook)[0]):
                continue
            defenders = board.attackers_mask(us, rook)
            if not defenders:
                yield Explanation(move, "queen_backs_invading_rook_against_king_capture",
                                  ("The queen joins the rook on its file and prevents the king taking it.",),
                                  bindings=(("rook", rook),), lines=((move,),))
            elif defenders == chess.BB_SQUARES[move.from_square]:
                yield from cover_knight_jump(context, move, rook)
