"""Queen activity."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_defends_bishop_and_pressures_center(context, moves):
    board = context.board
    color = board.turn
    opposing_bishops = board.pieces_mask(chess.BISHOP, not color)
    opposing_pawns = board.pieces_mask(chess.PAWN, not color) & CENTER
    own_bishops = board.pieces_mask(chess.BISHOP, color)
    for move in moves:
        child = context.child(move)
        file = chess.BB_FILES[chess.square_file(move.to_square)]
        targets = child.attacks_mask(move.to_square) & opposing_pawns & file
        if not targets:
            continue
        for take in child.generate_legal_captures(from_mask=opposing_bishops,
                                                  to_mask=child.attacks_mask(move.to_square) & own_bishops):
            reply = chess.Move(move.to_square, take.to_square)
            if not child.is_legal(chess.Move(take.from_square, move.to_square)) and play(child, take).is_legal(reply):
                yield Explanation(
                    move, "queen_defends_bishop_and_pressures_center",
                    ("The queen backs the attacked bishop against exchange while pressing a central pawn on its file.",),
                    bindings=(("bishop", take.to_square), ("center", chess.lsb(targets))),
                    lines=((move, take, reply),),
                )


@rule()
def queen_guards_center_pawn_and_attacked_knight(context):
    board = context.board
    color = board.turn
    pawns = board.pieces(chess.PAWN, color) & CENTER
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    knights = board.pieces_mask(chess.KNIGHT, color) & CENTER
    bishops = board.pieces_mask(chess.BISHOP, color)
    for pawn in pawns:
        for knight in board.attacks(pawn) & knights:
            if not board.attackers_mask(not color, knight) & enemy_knights:
                continue
            for move in board.generate_legal_moves(from_mask=board.pieces_mask(chess.QUEEN, color)):
                current = board.attacks(move.from_square)
                if (board.is_capture(move) or pawn not in current or knight in current
                        or not board.attackers_mask(color, move.from_square) & bishops):
                    continue
                child = context.child(move)
                queen_attacks = child.attacks(move.to_square)
                if pawn not in queen_attacks or knight not in queen_attacks:
                    continue
                if context.captures_on_landing(move):
                    continue
                yield Explanation(
                    move, "queen_guards_center_pawn_and_attacked_knight",
                    ("The queen keeps the central pawn covered and adds a defender to the knight it supports.",),
                    bindings=(("pawn", pawn), ("knight", knight)),
                    lines=((move,),),
                )


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_retreats_from_contested_file(context, moves):
    board = context.board
    color = board.turn
    queens = board.pieces_mask(chess.QUEEN, color)
    rooks = board.pieces_mask(chess.ROOK, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    if not queens or not rooks or not enemy_rooks:
        return
    knights = board.pieces(chess.KNIGHT, color)
    attacked_knights = chess.SquareSet(square for square in knights if board.attackers_mask(not color, square))
    home_pawns = chess.BB_RANK_2 if color else chess.BB_RANK_7
    advanced_pawns = board.pieces_mask(chess.PAWN, color) & ~home_pawns
    for move in moves:
        source, landing = move.from_square, move.to_square
        source_file = chess.BB_FILES[chess.square_file(source)]
        rearward = chess.square_rank(landing) < chess.square_rank(source) if color else (
            chess.square_rank(landing) > chess.square_rank(source)
        )
        if not rearward or chess.BB_SQUARES[landing] & source_file:
            continue
        if not (enemy_rooks & source_file and board.attackers_mask(color, source) & rooks & source_file):
            continue
        child = context.child(move)
        if context.captures_on_landing(move):
            continue
        attacks = child.attacks(landing)
        for knight in attacks & attacked_knights:
            yield Explanation(
                move, "queen_clears_rook_file_and_guards_attacked_knight",
                ("The queen steps off the rook's contested file and gives cover to an attacked knight.",),
                bindings=(("queen", landing), ("knight", knight)),
                lines=((move,),),
            )
        if board.attackers_mask(not color, source):
            landing_file = chess.BB_FILES[chess.square_file(landing)]
            for pawn in attacks & advanced_pawns & landing_file:
                if (pawn > landing) != color:
                    continue
                yield Explanation(
                    move, "attacked_queen_clears_rook_file_behind_pawn",
                    ("The threatened queen clears the rook's contested file and retreats behind an advanced pawn.",),
                    bindings=(("queen", landing), ("pawn", pawn)),
                    lines=((move,),),
                )
