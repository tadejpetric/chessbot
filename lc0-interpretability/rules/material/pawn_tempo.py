"""Pawn tempi against minor pieces and exchanges of doubled pawns."""

import chess

from ..core import Explanation
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.PAWN))
def pawn_tempo_against_minor(context, moves):
    board = context.board
    us = board.turn
    enemy = board.occupied_co[not us]
    for move in moves:
        if move.promotion:
            continue
        start, end = move.from_square, move.to_square
        targets = chess.BB_PAWN_ATTACKS[us][end] & enemy
        file = chess.BB_FILES[chess.square_file(start)]
        doubled = chess.popcount(board.pieces_mask(chess.PAWN, us) & file) > 1
        if board.piece_type_at(end) == chess.PAWN:
            if doubled and chess.BB_SQUARES[end] & CENTER:
                yield Explanation(move, "doubled_pawn_exchanges_into_center",
                                  ("A doubled pawn takes an opposing central pawn.",),
                                  lines=((move,),))
            if (targets & board.knights and chess.BB_SQUARES[end] & CENTER
                    and not any(board.piece_type_at(reply.from_square) == chess.PAWN
                                for reply in context.captures_on_landing(move))):
                yield Explanation(move, "pawn_takes_center_with_tempo_on_knight",
                                  ("The pawn takes in the center, attacking a knight with no immediate pawn recapture.",),
                                  bindings=(("knight", chess.lsb(targets & board.knights)),))
        for bishop in chess.scan_forward(targets & board.bishops):
            if (board.piece_type_at(end) == chess.PAWN and chess.BB_SQUARES[start] & CENTER
                    and chess.popcount(board.pieces_mask(chess.PAWN, not us)
                                       & chess.BB_FILES[chess.square_file(end)]) > 1):
                yield Explanation(move, "center_pawn_takes_with_tempo_on_bishop",
                                  ("The center pawn takes a doubled pawn and attacks a bishop.",),
                                  bindings=(("bishop", bishop),))
            elif (doubled and not board.is_capture(move) and board.attackers_mask(us, end) & board.pawns
                  and not board.attackers_mask(not us, end) & board.pawns):
                yield Explanation(move, "doubled_pawn_chases_bishop",
                                  ("A doubled pawn advances under pawn cover with tempo on the bishop.",),
                                  bindings=(("bishop", bishop),))
