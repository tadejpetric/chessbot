"""Center control and the queen's diagonal after the c-for-d exchange."""

import chess

from .open_d_file import exchanged_c_for_d
from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(when=exchanged_c_for_d)
def knight_checks_king_pawn_advance(context):
    board = context.board
    us = board.turn
    own, other = (chess.E3, chess.E5) if us else (chess.E6, chess.E4)
    advance = chess.E4 if us else chess.E5
    if (board.piece_at(own) != chess.Piece(chess.PAWN, us)
            or board.piece_at(other) != chess.Piece(chess.PAWN, not us)
            or board.piece_at(advance) or board.attackers_mask(us, advance) & board.pawns):
        return
    for move in context.query(moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS & chess.BB_FILE_B,
                                      to_mask=chess.BB_FILE_C, capture=False)):
        end = move.to_square
        if not (chess.BB_KNIGHT_ATTACKS[end] & chess.BB_SQUARES[advance]
                and board.attackers_mask(us, end) & board.pawns & chess.BB_FILE_D):
            continue
        child = context.child(move)
        push = chess.Move(other, advance)
        take = chess.Move(end, advance)
        if child.is_legal(push) and play(child, push).is_legal(take):
            yield Explanation(move, "queen_knight_covers_unprotected_king_pawn_advance_after_c_for_d",
                              ("With the e-pawn one step out, the d-pawn still supports knight development."
                               " The knight can take an e-pawn that advances into the center.",),
                              bindings=(("advance", advance),), lines=((move, push, take),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False))
def knight_saves_pawn_preserving_queen_cover(context, moves):
    board = context.board
    us = board.turn
    knights = board.pieces_mask(chess.KNIGHT, us) & CENTER
    for knight in chess.scan_forward(knights):
        queens = board.attackers_mask(us, knight) & board.queens & chess.BB_FILES[chess.square_file(knight)]
        if not queens:
            continue
        for move in moves:
            end = move.to_square
            targets = chess.BB_KNIGHT_ATTACKS[end] & CENTER & board.pieces_mask(chess.PAWN, us)
            for pawn in chess.scan_forward(targets):
                if (board.is_attacked_by(us, pawn) or not board.attackers_mask(not us, pawn) & board.knights
                        or not context.child(move).attackers_mask(us, knight) & queens):
                    continue
                yield Explanation(move, "knight_saves_center_pawn_preserving_queen_defense_of_other_knight",
                                  ("The knight covers the loose central pawn while leaving the queen's file"
                                   " open to the other knight.",),
                                  bindings=(("pawn", pawn), ("knight", knight)), lines=((move,),))


def queen_targets_f_pawn(context):
    board = context.board
    us = board.turn
    target = chess.F2 if us else chess.F7
    if not board.has_kingside_castling_rights(us) or board.piece_at(target) != chess.Piece(chess.PAWN, us):
        return 0
    return board.attackers_mask(not us, target) & board.queens & chess.BB_DIAG_ATTACKS[target][0]


@rule(when=queen_targets_f_pawn)
def bishop_and_king_relieve_pin(context):
    board = context.board
    us = board.turn
    for knight in board.pieces(chess.KNIGHT, us):
        if not board.is_pinned(us, knight) or not board.attackers_mask(not us, knight) & board.bishops:
            continue
        pawns = chess.BB_KNIGHT_ATTACKS[knight] & CENTER & board.pieces_mask(chess.PAWN, us)
        for pawn in chess.scan_forward(pawns):
            if not board.attackers_mask(not us, pawn) & board.knights:
                continue
            for move in context.query(moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS & chess.BB_FILE_F,
                                              capture=False)):
                if (context.child(move).attacks_mask(move.to_square) & chess.BB_SQUARES[pawn]
                        and not context.captures_on_landing(move)):
                    yield Explanation(move, "king_bishop_covers_pawn_with_pinned_knight_and_queen_on_f_pawn",
                                      ("The king bishop supports the center pawn whose knight is pinned."
                                       " It also clears the way to castle while a queen eyes the f-pawn.",),
                                      bindings=(("pawn", pawn), ("knight", knight)), lines=((move,),))
            for move in board.generate_castling_moves():
                if board.is_kingside_castling(move) and not context.child(move).is_pinned(us, knight):
                    yield Explanation(move, "castle_frees_center_defender_while_queen_targets_f_pawn",
                                      ("Castling releases the knight defending the center"
                                       " and puts the rook behind the f-pawn targeted by the queen.",),
                                      bindings=(("knight", knight),), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT, check=False))
def bishop_opens_queen_file_onto_second_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        file = chess.BB_FILES[chess.square_file(start)]
        for queen in chess.scan_forward(board.attackers_mask(us, start) & board.queens & file):
            child = context.child(move)
            knights = child.attacks_mask(queen) & file & child.pieces_mask(chess.KNIGHT, not us)
            if not knights:
                continue
            for back in context.captures_on_landing(move):
                if board.piece_type_at(back.from_square) != chess.PAWN:
                    continue
                after = play(child, back)
                pawns = after.pieces_mask(chess.PAWN, not us) & chess.BB_FILES[chess.square_file(end)]
                if pawns.bit_count() >= 2:
                    yield Explanation(move, "bishop_takes_knight_doubling_pawns_and_uncovering_other_knight",
                                      ("The bishop takes a knight and uncovers the queen's attack on the other."
                                       " A pawn recapture leaves doubled pawns.",),
                                      bindings=(("queen", queen), ("knight", chess.lsb(knights))),
                                      lines=((move, back),))
