"""Pawn moves uncovering attacks and defenses on a knight's destination."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


def queen_behind_pawn(board, color, target):
    queens = board.pieces_mask(chess.QUEEN, color) & chess.BB_DIAG_ATTACKS[target][0]
    for queen in chess.scan_forward(queens):
        screen = chess.between(queen, target) & board.occupied
        if screen.bit_count() == 1 and screen & board.pieces_mask(chess.PAWN, color):
            yield queen, screen


def pawn_clearances(board, pawn, queen, target):
    for push in board.generate_legal_moves(from_mask=pawn, to_mask=~board.occupied):
        if not push.promotion and not board.is_capture(push):
            child = play(board, push)
            if child.attacks_mask(queen) & chess.BB_SQUARES[target]:
                yield push, child


@rule(moves=moves_by(chess.KNIGHT, target=chess.PAWN))
def knight_capture_between_queen_diagonals(context, moves):
    us = context.board.turn
    for move in moves:
        end = move.to_square
        if context.captures_on_landing(move):
            continue
        child = context.child(move)
        for queen, pawn in queen_behind_pawn(child, us, end):
            for enemy, blocker in queen_behind_pawn(child, not us, end):
                lines = []
                for push, attacked in pawn_clearances(child, blocker, enemy, end):
                    for step, defended in pawn_clearances(attacked, pawn, queen, end):
                        if not defended.attacks_mask(step.to_square) & defended.pieces_mask(chess.BISHOP, not us):
                            continue
                        take, back = chess.Move(enemy, end), chess.Move(queen, end)
                        if defended.is_legal(take) and play(defended, take).is_legal(back):
                            lines.append((move, push, step, take, back))
                            break
                    else:
                        break
                else:
                    if lines:
                        yield Explanation(move, "knight_takes_pawn_with_matching_queen_clearance_against_bishop",
                                          ("The knight wins a pawn. Each quiet pawn move uncovering a queen"
                                           " attack can be met by a pawn push that attacks the bishop and"
                                           " uncovers the other queen's defense of the knight.",),
                                          bindings=(("queen", queen), ("opponent", enemy)), lines=tuple(lines))
