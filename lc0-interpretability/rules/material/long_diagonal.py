"""Pawn captures and forcing exchanges along an open bishop diagonal."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN))
def pawn_capture_chain(context, moves):
    board = context.board
    us = board.turn
    enemy = board.pieces_mask(chess.PAWN, not us)
    for move in moves:
        start, end = move.from_square, move.to_square
        targets = chess.BB_PAWN_ATTACKS[us][end] & enemy
        if not targets:
            continue
        attackers = board.attackers_mask(not us, start) & board.bishops
        if (chess.BB_SQUARES[start] & CENTER and targets & (chess.BB_FILE_D | chess.BB_FILE_E)
                and attackers and not any(exchange_on(board, b)[0] for b in chess.scan_forward(attackers))):
            yield Explanation(move, "center_pawn_escapes_bishop_with_chain_capture",
                              ("The center pawn takes a pawn and attacks another while escaping a bishop"
                               " that cannot itself be won immediately.",),
                              bindings=(("target", chess.lsb(targets)),))
        sixth = chess.BB_RANK_6 if us else chess.BB_RANK_3
        if chess.BB_SQUARES[end] & sixth and targets & (chess.BB_FILE_D | chess.BB_FILE_E):
            yield Explanation(move, "pawn_captures_to_sixth_attacking_center_pawn",
                              ("The pawn captures onto the sixth rank, attacking a central pawn on its home square.",),
                              bindings=(("pawn", end),))


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT, check=True))
def checking_bishop_damages_structure(context, moves):
    for move in moves:
        child = context.child(move)
        for reply in context.captures_on_landing(move):
            if child.piece_type_at(reply.from_square) != chess.PAWN:
                continue
            after = play(child, reply)
            pawns = after.pieces_mask(chess.PAWN, child.turn)
            if chess.popcount(pawns & chess.BB_FILES[chess.square_file(reply.to_square)]) >= 2:
                yield Explanation(move, "bishop_takes_knight_with_check_doubling_pawns",
                                  ("A checking bishop exchange doubles pawns on a pawn recapture.",),
                                  lines=((move, reply),))


@rule(moves=moves_by(chess.PAWN, target=chess.BISHOP))
def pawn_takes_checking_bishop(context, moves):
    for move in moves:
        if move.to_square in context.board.checkers():
            yield Explanation(move, "pawn_takes_checking_bishop",
                              ("The pawn removes the checking bishop.",), lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, target=chess.PAWN))
def queen_collects_advanced_pawn(context, moves):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    for move in moves:
        if context.captures_on_landing(move):
            continue
        if chess.BB_SQUARES[move.to_square] & third:
            yield Explanation(move, "queen_removes_pawn_on_own_third",
                              ("The queen removes an advanced pawn on the third rank without an immediate recapture.",),
                              lines=((move,),))
        if (chess.BB_SQUARES[move.to_square] & chess.BB_FILE_F
                and not board.is_attacked_by(not us, move.to_square)
                and board.king(not us) in (chess.E1, chess.E8)):
            yield Explanation(move, "queen_takes_loose_f_pawn_before_castling",
                              ("The queen takes an undefended f-pawn while the opposing king is still in the center.",),
                              lines=((move,),))
