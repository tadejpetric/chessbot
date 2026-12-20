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
    move = chess.Move(source, source + 2 * step)
    if board.piece_at(source) != chess.Piece(chess.PAWN, color) or not board.is_legal(move):
        return
    child = context.child(move)
    for take in child.generate_legal_captures(from_mask=child.pawns & chess.BB_FILE_C,
                                              to_mask=chess.BB_SQUARES[move.to_square]):
        replied = play(child, take)
        develop = chess.Move(bishop, source)
        if not replied.is_legal(develop):
            continue
        faced = play(replied, develop)
        # Once the c-pawn leaves the rank, the queen can attack it
        # along that rank from the bishop's long diagonal.
        ready = play(faced, chess.Move.null())
        posts = (faced.attacks_mask(source) & chess.BB_RANKS[chess.square_rank(move.to_square)]
                 & (chess.BB_FILE_D | chess.BB_FILE_E))
        for queen in ready.generate_legal_moves(from_mask=ready.queens, to_mask=posts):
            after = play(ready, queen)
            if ready.is_capture(queen) or not after.attacks_mask(queen.to_square) & chess.BB_SQUARES[move.to_square]:
                continue
            yield Explanation(
                move, "wing_gambit_opens_diagonal_for_remaining_bishop",
                ("If the c-pawn takes, the bishop can develop on the long diagonal."
                 " It supports a central queen move attacking that pawn along the opened rank.",),
                bindings=(("bishop", bishop), ("queen_post", queen.to_square)),
                lines=((move, take, develop),),
            )
