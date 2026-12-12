"""Bishop pins."""

import chess

from ..core import Explanation
from ..queries import CENTER, bishop_pins_knight_to_king
from ..registry import rule


@rule()
def pawn_chases_bishop_pinning_knight(context):
    board = context.board
    color = board.turn
    home = chess.BB_RANK_2 if color else chess.BB_RANK_7
    pawns = board.pieces_mask(chess.PAWN, color)
    queens = board.pieces_mask(chess.QUEEN, color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    if not queens or not knights or not enemy_bishops or not any(board.generate_castling_moves()):
        return
    forward = 8 if color else -8
    for move in board.generate_legal_moves(from_mask=pawns & home & (chess.BB_FILE_A | chess.BB_FILE_H)):
        landing = move.to_square
        targets = chess.BB_PAWN_ATTACKS[color][landing] & enemy_bishops
        if landing - move.from_square != forward or not targets:
            continue
        child = context.child(move)
        if not child.attackers_mask(color, landing) & pawns:
            continue
        for bishop in chess.scan_forward(targets):
            for queen in chess.scan_forward(queens):
                screen = chess.between(bishop, queen) & board.occupied
                if screen.bit_count() == 1 and screen & knights & board.attacks_mask(bishop):
                    yield Explanation(
                        move, "pawn_chases_bishop_pinning_knight",
                        ("A pawn-backed advance challenges the bishop pin before the king castles.",),
                        bindings=(("pawn", landing), ("bishop", bishop), ("knight", chess.lsb(screen)),
                                  ("queen", queen)),
                        lines=((move,),),
                    )


@rule()
def edge_pawn_challenges_bishop_pin_to_king(context):
    board = context.board
    color = board.turn
    home = chess.BB_RANK_2 if color else chess.BB_RANK_7
    pawns = board.pieces_mask(chess.PAWN, color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    forward = 8 if color else -8
    for move in board.generate_legal_moves(from_mask=pawns & home & (chess.BB_FILE_A | chess.BB_FILE_H)):
        target = move.to_square
        challenged = chess.BB_PAWN_ATTACKS[color][target] & enemy_bishops
        if target - move.from_square != forward or not challenged:
            continue
        child = context.child(move)
        if not child.attackers_mask(color, target) & pawns:
            continue
        for bishop in chess.scan_forward(challenged):
            pinned = board.attacks_mask(bishop) & knights
            for knight in chess.scan_forward(pinned):
                if not bishop_pins_knight_to_king(board, color, bishop, knight):
                    continue
                defended = board.attacks_mask(knight) & pawns & CENTER
                if any(board.attackers_mask(not color, pawn) & enemy_pawns for pawn in chess.scan_forward(defended)):
                    continue
                yield Explanation(
                    move, "edge_pawn_challenges_bishop_pin_to_king",
                    ("A neighboring pawn supports the advance against the bishop pinning the knight to its king.",),
                    bindings=(("pawn", target), ("bishop", bishop), ("knight", knight)),
                    lines=((move,),),
                )


@rule()
def bishop_pins_knight_guarding_contested_pawn(context):
    board = context.board
    color = board.turn
    for pawn in board.pieces(chess.PAWN, not color) & CENTER:
        if not board.attackers_mask(color, pawn):
            continue
        knights = board.attackers(not color, pawn) & board.pieces(chess.KNIGHT, not color)
        if not knights:
            continue
        for move in board.generate_legal_moves(from_mask=board.pieces_mask(chess.BISHOP, color)):
            child = context.child(move)
            for knight in child.attacks(move.to_square) & knights:
                for queen in child.pieces(chess.QUEEN, not color):
                    if chess.between(move.to_square, queen) & child.occupied != chess.BB_SQUARES[knight]:
                        continue
                    yield Explanation(
                        move, "bishop_pins_knight_guarding_contested_pawn",
                        ("The bishop pins to the queen a knight that guards a central pawn under attack.",),
                        bindings=(("knight", knight), ("queen", queen), ("central_pawn", pawn)),
                        lines=((move,),),
                    )


@rule()
def bishop_retreat_keeps_diagonal_off_pawn_file(context):
    board = context.board
    color = board.turn
    pawn_rank = 1 if color else 6
    pawns = board.pieces(chess.PAWN, color) & CENTER
    enemy_home_pawns = board.pieces_mask(chess.PAWN, not color) & (chess.BB_RANK_7 if color else chess.BB_RANK_2)
    if not pawns or not enemy_home_pawns or not any(board.generate_castling_moves()):
        return
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    for move in board.generate_legal_moves(from_mask=board.pieces_mask(chess.BISHOP, color),
                                           to_mask=chess.BB_RANKS[pawn_rank]):
        if board.is_capture(move) or not board.attackers_mask(not color, move.from_square) & enemy_knights:
            continue
        child = context.child(move)
        if context.captures_on_landing(move):
            continue
        targets = board.attacks(move.from_square) & child.attacks(move.to_square) & enemy_home_pawns
        for target in targets:
            if not (chess.BB_SQUARES[target] & (chess.BB_FILE_G | chess.BB_FILE_H)):
                continue
            for pawn in pawns:
                file = chess.BB_FILES[chess.square_file(pawn)]
                alternative = board.attacks(move.from_square) & chess.between(move.from_square, move.to_square) & file
                if alternative and chess.square_distance(move.to_square, target) > chess.square_distance(move.from_square, target):
                    yield Explanation(
                        move, "bishop_retreat_keeps_diagonal_off_pawn_file",
                        ("The bishop evades the knight attack and keeps sight of the king's shelter.",
                         "The nearer retreat would leave the bishop on the central pawn's file."),
                        bindings=(("bishop", move.to_square), ("pawn", pawn), ("shelter_pawn", target)),
                        lines=((move,),),
                    )
