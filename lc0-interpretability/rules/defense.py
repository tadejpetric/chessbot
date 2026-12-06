"""Consequences of legal check evasions."""

import chess

from .core import Explanation, Strength
from .geometry import mating_checks


# Tested-by: test_reasoning.MechanicsTests.test_defender_must_interpose_when_king_escape_allows_mate
def only_safe_evasion(context):
    board = context.board
    if not board.is_check():
        return
    safe, refuted = [], []
    for move in board.legal_moves:
        mate = next(mating_checks(context.child(move)), None)
        if mate is None:
            safe.append(move)
        else:
            refuted.append((move, mate))
    for move, mate in refuted:
        yield Explanation(move, "allows_mate_after_evasion",
                          ("The opponent has an immediate mate.",), ((move, mate),))
    if len(safe) != 1 or not refuted:
        return
    move = safe[0]
    is_block = board.piece_type_at(move.from_square) != chess.KING and not board.is_capture(move)
    fact = "Interpose to answer the check." if is_block else "Answer the check with the unique safe evasion."
    yield Explanation(
        move, "avoid_mate_in_one",
        (fact, "Every other legal evasion gives the opponent an immediate mate."),
        tuple(refuted), Strength.ONLY_SAFE_EVASION,
    )


def queen_evades_bishop_behind_contested_pawn(context):
    board = context.board
    color = board.turn
    queens = board.pieces(chess.QUEEN, color)
    bishops = board.pieces_mask(chess.BISHOP, not color)
    own_pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    center = chess.BB_D4 | chess.BB_D5 | chess.BB_E4 | chess.BB_E5
    for queen in queens:
        if not board.attackers_mask(not color, queen) & bishops:
            continue
        for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[queen]):
            if board.is_capture(move) or chess.square_file(queen) == chess.square_file(move.to_square):
                continue
            target = move.to_square
            file = chess.BB_FILES[chess.square_file(target)]
            if not (file & enemy_pawns and file & enemy_knights):
                continue
            child = context.child(move)
            attacks = child.attacks_mask(target)
            if not attacks & enemy_pawns & center:
                continue
            if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[target])):
                continue
            for pawn in chess.scan_forward(attacks & file & own_pawns):
                if (pawn > target) != color or not board.attackers_mask(not color, pawn) & enemy_pawns:
                    continue
                for knight in chess.scan_forward(file & enemy_knights):
                    if (knight > pawn) != color or chess.between(pawn, knight) & child.occupied:
                        continue
                    if not any((opposing_pawn > knight) == color
                               for opposing_pawn in chess.scan_forward(file & enemy_pawns)):
                        continue
                    yield Explanation(
                        move, "queen_evades_bishop_behind_contested_pawn",
                        ("The queen escapes the bishop and backs a pawn under attack on a contested file.",
                         "The queen also attacks an enemy pawn in the center."),
                        lines=((move,),),
                        bindings=(("queen", target), ("supported_pawn", pawn), ("opposing_knight", knight)),
                    )
