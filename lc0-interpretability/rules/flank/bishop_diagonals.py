"""Wing pawn moves that open a bishop diagonal."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN, to_mask=EDGE_FILES))
def flank_pawn_escapes_bishop_and_opens_bishop_cover(context, moves):
    board = context.board
    color = board.turn
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    own_bishops = board.pieces_mask(chess.BISHOP, color)
    for move in moves:
        if not board.attackers_mask(not color, move.from_square) & enemy_bishops:
            continue
        child = context.child(move)
        land = move.to_square
        opened = child.attackers_mask(color, land) & own_bishops & ~board.attackers_mask(color, land)
        for take in child.generate_legal_captures(from_mask=enemy_rooks, to_mask=chess.BB_SQUARES[land]):
            for reply in play(child, take).generate_legal_captures(from_mask=opened, to_mask=chess.BB_SQUARES[land]):
                yield Explanation(
                    move, "flank_pawn_escapes_bishop_and_opens_bishop_cover",
                    ("The pawn leaves the opposing bishop's attack and opens a friendly bishop's diagonal.",
                     "Taking the pawn with the rook would allow a bishop recapture."),
                    bindings=(("covering_bishop", reply.from_square), ("pawn", land)),
                    lines=((move, take, reply),),
                )


@rule()
def wing_gambit_opens_diagonal_for_remaining_bishop(context):
    board = context.board
    color = board.turn
    bishops = board.pieces(chess.BISHOP, color)
    home_rank = 0 if color else 7
    pawn_rank = 1 if color else 6
    step = 8 if color else -8
    bishop = chess.square(2, home_rank)
    if bishops != chess.SquareSet(chess.BB_SQUARES[bishop]):
        return
    source = chess.square(1, pawn_rank)
    edge = chess.square(0, pawn_rank)
    move = chess.Move(source, source + 2 * step)
    if (board.piece_at(source) != chess.Piece(chess.PAWN, color)
            or board.piece_at(edge) != chess.Piece(chess.PAWN, color) or not board.is_legal(move)):
        return
    child = context.child(move)
    opposing_pawns = child.pieces_mask(chess.PAWN, not color)
    contested = chess.BB_PAWN_ATTACKS[color][move.to_square] & opposing_pawns & chess.BB_FILE_C
    challenge = chess.Move(edge, edge + step)
    for square in chess.scan_forward(contested):
        take = chess.Move(square, move.to_square)
        if not child.is_legal(take):
            continue
        replied = play(child, take)
        if replied.is_legal(challenge):
            after = play(replied, challenge)
            acceptance = chess.Move(move.to_square, challenge.to_square)
            recapture = chess.Move(bishop, challenge.to_square)
            if after.is_legal(acceptance) and play(after, acceptance).is_legal(recapture):
                yield Explanation(
                    move, "wing_gambit_opens_diagonal_for_remaining_bishop",
                    ("The b-pawn challenges the opposing c-pawn and opens a path for the bishop.",
                     "If the pawn accepts both offers, the bishop recaptures on the opened diagonal."),
                    bindings=(("bishop", bishop), ("opposing_pawn", square)),
                    lines=((move, take, challenge, acceptance, recapture),),
                )
