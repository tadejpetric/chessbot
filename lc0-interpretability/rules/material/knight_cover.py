"""Reinforcing a central break and exchanging a knight beside the king."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, from_mask=EDGE_FILES, capture=False))
def rim_knight_backs_break(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_2 if us else chess.BB_RANK_7
    forward = 8 if us else -8
    for move in moves:
        if not chess.BB_SQUARES[move.to_square] & home:
            continue
        for square in chess.scan_forward(chess.BB_KNIGHT_ATTACKS[move.to_square] & CENTER):
            if (chess.BB_SQUARES[square + forward] & board.pieces_mask(chess.PAWN, not us)
                    and board.attackers_mask(us, square) & board.pawns
                    and not board.occupied & chess.BB_SQUARES[square]):
                yield Explanation(move, "rim_knight_backs_center_blockade",
                                  ("The rim knight joins a pawn in covering the square in front of an enemy center pawn.",),
                                  bindings=(("blockade", square),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_guards_attacked_knight(context, moves):
    board = context.board
    us = board.turn
    nearby = board.pieces_mask(chess.KNIGHT, us) & chess.BB_KING_ATTACKS[board.king(us)]
    for knight in chess.scan_forward(nearby):
        if not board.attackers_mask(not us, knight) & board.bishops:
            continue
        for move in moves:
            if (not board.attacks_mask(move.from_square) & nearby
                    and context.child(move).attacks_mask(move.to_square) & chess.BB_SQUARES[knight]
                    and chess.square_rank(knight) == chess.square_rank(move.to_square)
                    and not context.captures_on_landing(move)):
                protected = context.child(move).attacks_mask(move.to_square) & board.pieces_mask(chess.PAWN, us)
                for pawn in chess.scan_forward(protected):
                    if board.attackers_mask(not us, pawn) & board.rooks:
                        yield Explanation(move, "queen_guards_knight_and_rook_target",
                                          ("The queen covers the attacked knight and a pawn targeted by a rook.",),
                                          bindings=(("pawn", pawn), ("knight", knight)))
                yield Explanation(move, "queen_covers_knight_beside_king",
                                  ("The queen adds lateral protection to a knight beside the king attacked by a bishop.",),
                                  bindings=(("knight", knight),))


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT))
def bishop_deflects_queen_from_center(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        if chess.square_distance(move.to_square, board.king(not us)) != 1:
            continue
        child = context.child(move)
        for reply in context.captures_on_landing(move):
            if child.piece_type_at(reply.from_square) != chess.QUEEN:
                continue
            after = play(child, reply)
            loose = (board.attacks_mask(reply.from_square) & ~after.attacks_mask(reply.to_square)
                     & CENTER & board.pieces_mask(chess.PAWN, not us))
            for take in after.generate_legal_captures(from_mask=after.pawns, to_mask=loose):
                yield Explanation(move, "bishop_deflects_queen_from_center",
                                  ("Trading for the knight beside the king draws a recapturing queen away from a central pawn.",),
                                  lines=((move, reply, take),))


@rule(moves=moves_by(chess.QUEEN, target=chess.BISHOP))
def queen_spares_king_recapture(context, moves):
    board = context.board
    for move in moves:
        alt = chess.Move(board.king(board.turn), move.to_square)
        if board.is_legal(alt) and not context.captures_on_landing(move):
            yield Explanation(move, "queen_takes_bishop_instead_of_king",
                              ("The queen takes a bishop that the king would otherwise have to step out to capture.",),
                              lines=((move,), (alt,)))
