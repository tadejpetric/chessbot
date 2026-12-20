"""Development on the open c-file and the knight route to a protected outpost."""

import chess

from ..core import Explanation
from ..geometry import exchange_on
from ..queries import CENTER, EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, to_mask=chess.BB_FILE_C, capture=False))
def develop_towards_queen_chase(context, moves):
    board = context.board
    us = board.turn
    enemy = board.pieces_mask(chess.QUEEN, not us)
    outpost = chess.C5 if us else chess.C4
    if board.pawns & chess.BB_FILE_C or not enemy:
        return
    guards = board.attackers_mask(us, outpost) & board.pawns
    if not guards & chess.BB_FILE_D or not guards & chess.BB_FILE_B:
        return
    for move in moves:
        if exchange_on(context.child(move), move.to_square)[0]:
            continue
        via = chess.BB_KNIGHT_ATTACKS[move.to_square] & EDGE_FILES & ~board.occupied
        for square in chess.scan_forward(via & chess.BB_KNIGHT_ATTACKS[outpost]):
            targets = chess.BB_KNIGHT_ATTACKS[square] & enemy
            if targets:
                yield Explanation(move, "knight_develops_toward_queen_chase_and_pawn_backed_outpost",
                                  ("From the c-file the knight can head to the edge to attack the queen."
                                   " A further hop reaches a square guarded by both the b- and d-pawns.",),
                                  bindings=(("via", square), ("queen", chess.lsb(targets)), ("outpost", outpost)),
                                  lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS & chess.BB_FILE_C, capture=False))
def clear_open_file_for_rook(context, moves):
    board = context.board
    us = board.turn
    if board.pawns & chess.BB_FILE_C:
        return
    pawns = board.pieces_mask(chess.PAWN, us)
    for move in moves:
        child = context.child(move)
        rooks = child.attackers_mask(us, move.from_square) & board.rooks & chess.BB_CORNERS
        if not rooks or context.captures_on_landing(move):
            continue
        for support in chess.scan_forward(child.attacks_mask(move.to_square) & pawns & chess.BB_FILE_E):
            if child.attacks_mask(support) & pawns & CENTER:
                yield Explanation(move, "bishop_guards_pawn_chain_clearing_open_c_file_for_rook",
                                  ("The bishop develops to guard the e-pawn supporting the center."
                                   " The corner rook gains access to the open c-file.",),
                                  bindings=(("rook", chess.lsb(rooks)), ("support", support)), lines=((move,),))
