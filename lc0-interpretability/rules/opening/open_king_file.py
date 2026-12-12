"""Development and rook activity with both e-pawns gone."""

import chess

from ..core import Explanation
from ..queries import CENTER, moves_by
from ..registry import rule


def open_king_file(context):
    return not context.board.pawns & chess.BB_FILE_E


@rule(when=open_king_file)
def bishop_clears_king_side(context):
    board = context.board
    us = board.turn
    if not board.has_kingside_castling_rights(us) or not board.pieces_mask(chess.KNIGHT, us) & CENTER:
        return
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    for move in context.query(moves_by(chess.BISHOP, from_mask=home & chess.BB_FILE_F, capture=False)):
        if chess.BB_SQUARES[move.to_square] & chess.BB_FILE_E:
            yield Explanation(move, "bishop_screens_open_king_file_for_castling",
                              ("The bishop screens the king on the open e-file and clears the way to castle.",),
                              lines=((move,),))


@rule(when=open_king_file)
def knight_development_challenges_center(context):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    enemy = board.pieces_mask(chess.KNIGHT, not us) & CENTER
    for move in context.query(moves_by(chess.KNIGHT, from_mask=home, capture=False)):
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & enemy
        if targets and board.attackers_mask(us, end) & board.queens:
            if board.pieces_mask(chess.BISHOP, not us) & chess.BB_FILE_E and any(
                   board.attackers_mask(not us, pawn) & board.knights & ~targets
                   for pawn in chess.scan_forward(board.pieces_mask(chess.PAWN, us) & CENTER)):
                yield Explanation(move, "knight_challenges_outpost_under_double_knight_pressure",
                                  ("A queen-backed knight challenges an outpost while a second enemy knight attacks a central pawn.",),
                                  lines=((move,),))
            yield Explanation(move, "knight_challenges_outpost_under_queen_cover",
                              ("With the e-file open a knight develops under the queen's cover to challenge an outpost.",),
                              bindings=(("outpost", chess.lsb(targets)),))


@rule(when=open_king_file)
def rook_claims_open_king_file(context):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    king = board.king(us)
    if not board.queens or board.knights & CENTER:
        return
    for move in context.query(moves_by(chess.ROOK, to_mask=home & chess.BB_FILE_E, capture=False)):
        if (chess.square_distance(king, move.from_square) == 1
                and context.child(move).attacks_mask(move.to_square) & board.pieces_mask(chess.BISHOP, not us)):
            yield Explanation(move, "king_rook_faces_bishop_on_e_file",
                              ("The rook beside the king attacks a bishop along the open e-file.",),
                              lines=((move,),))


@rule(when=open_king_file)
def pawn_reinforces_challenged_outpost(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.PAWN, capture=False, from_mask=chess.BB_FILE_F)):
        for knight in chess.scan_forward(chess.BB_PAWN_ATTACKS[us][move.to_square] & CENTER & board.pieces_mask(chess.KNIGHT, us)):
            if board.attackers_mask(not us, knight) & board.knights:
                yield Explanation(move, "f_pawn_reinforces_knight_against_knight",
                                  ("The f-pawn reinforces a central knight challenged by an opposing knight.",),
                                  bindings=(("knight", knight),))
