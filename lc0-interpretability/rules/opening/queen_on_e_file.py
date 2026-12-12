"""Attacks and second defenders on the half-open e-file."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.QUEEN, to_mask=chess.BB_FILE_E, capture=False))
def queen_contests_pawn_on_e_file(context, moves):
    board = context.board
    us = board.turn
    pawns = board.pieces_mask(chess.PAWN, not us) & CENTER & chess.BB_FILE_E
    if not pawns:
        return
    for move in moves:
        end = move.to_square
        child = context.child(move)
        if context.captures_on_landing(move):
            continue
        for pawn in chess.scan_forward(child.attacks_mask(end) & pawns):
            if not board.attackers_mask(us, pawn) & board.knights:
                continue
            defenders = board.attackers_mask(not us, pawn)
            if (chess.BB_SQUARES[move.from_square] & chess.BB_BACKRANKS and defenders & board.knights
                    and not defenders & board.bishops and board.has_castling_rights(us)):
                yield Explanation(move, "queen_develops_to_join_knight_against_e_pawn",
                                  ("Before castling, the queen adds a second attack against a knight-defended e-pawn.",),
                                  bindings=(("pawn", pawn),), lines=((move,),))
            if (chess.BB_SQUARES[end] & CENTER and board.attackers_mask(us, end) & board.pawns
                    and defenders & board.knights and defenders & board.bishops):
                yield Explanation(move, "queen_occupies_center_against_e_pawn_defended_by_bishop_and_knight",
                                  ("The queen takes a pawn-backed central square in front of an e-pawn"
                                   " defended by both bishop and knight.",),
                                  bindings=(("pawn", pawn),), lines=((move,),))


@rule()
def castle_against_e_file_pressure(context):
    board = context.board
    us = board.turn
    opposing_queen = board.pieces_mask(chess.QUEEN, not us) & chess.BB_FILE_E
    if not opposing_queen:
        return
    for move in board.generate_castling_moves():
        if not board.is_kingside_castling(move):
            continue
        child = context.child(move)
        rook = child.king(us) - 1
        for pawn in chess.scan_forward(child.attacks_mask(rook) & board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_F):
            if board.attackers_mask(not us, pawn) & board.bishops:
                yield Explanation(move, "castle_off_queen_file_with_rook_defending_f_pawn",
                                  ("The king leaves the opposing queen's file. The castling rook guards the f-pawn"
                                   " against a bishop.",),
                                  bindings=(("rook", rook), ("pawn", pawn)), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS & chess.BB_FILE_C, capture=False))
def develop_against_central_queen(context, moves):
    board = context.board
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, not us) & chess.BB_FILE_E
    if not queens:
        return
    for move in moves:
        end = move.to_square
        child = context.child(move)
        for entry in chess.scan_forward(child.attacks_mask(end) & CENTER & chess.BB_FILE_E & ~board.occupied):
            if not child.attackers_mask(not us, entry) & queens:
                continue
            for pawn in chess.scan_forward(child.attacks_mask(end) & board.pieces_mask(chess.PAWN, not us)):
                if not chess.between(end, pawn) & chess.BB_SQUARES[entry]:
                    continue
                for queen in child.generate_legal_moves(from_mask=queens, to_mask=chess.BB_SQUARES[entry]):
                    take = chess.Move(end, entry)
                    if play(child, queen).is_legal(take):
                        yield Explanation(move, "bishop_denies_central_queen_entry_attacking_support_pawn",
                                          ("The bishop controls the queen's entry and attacks the pawn supporting it.",),
                                          bindings=(("pawn", pawn),), lines=((move, queen, take),))
        if not (chess.BB_SQUARES[end] & chess.BB_FILE_E and queens & CENTER):
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.BISHOP:
                continue
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=after.rooks & chess.BB_FILE_E, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "bishop_challenges_bishop_with_e_file_rook_recapture",
                                  ("Opposite a central queen, the bishop offers a trade with a rook recapture.",),
                                  lines=((move, take, back),))
