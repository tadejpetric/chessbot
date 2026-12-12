"""Discoveries."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


def checking_discoveries(board, mover, slider, *, file_only=False):
    """Prove that a checking clearance allows the same queen capture after every reply."""
    us = board.turn
    movers = board.pieces_mask(mover, us)
    if not movers or not board.pieces_mask(slider, us):
        return
    for target in board.pieces(chess.QUEEN, not us):
        for origin in board.pieces(slider, us):
            if file_only and chess.square_file(origin) != chess.square_file(target):
                continue
            screen = chess.between(origin, target) & board.occupied
            if chess.popcount(screen) != 1 or not screen & movers:
                continue
            for check in board.generate_legal_moves(from_mask=screen):
                if not board.gives_check(check):
                    continue
                child = play(board, check)
                capture = chess.Move(origin, target)
                if not child.attacks_mask(origin) & chess.BB_SQUARES[target]:
                    continue
                lines = []
                for reply in child.legal_moves:
                    if reply.from_square == target or not play(child, reply).is_legal(capture):
                        break
                    lines.append((check, reply, capture))
                else:
                    if lines:
                        yield check, origin, target, tuple(lines)


def bishop_checks_unmasking_rook_capture_of_queen(board):
    yield from checking_discoveries(board, chess.BISHOP, chess.ROOK, file_only=True)


@rule()
def rook_check_unmasks_queen(context):
    for check, queen, target, lines in checking_discoveries(context.board, chess.ROOK, chess.QUEEN):
        yield Explanation(
            check, "rook_check_unmasks_queen_capture",
            ("The checking rook uncovers the opposing queen. The queen capture is legal after every evasion.",),
            bindings=(("rook", check.to_square), ("queen", queen), ("opposing_queen", target)),
            lines=lines,
        )


@rule(moves=moves_by(chess.KNIGHT, check=True))
def knight_check_clears_rook_entry(context, moves):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.ROOK, us) or not board.pieces_mask(chess.QUEEN, us):
        return
    for move in moves:
        child = context.child(move)
        for reply in context.captures_on_landing(move):
            if child.piece_type_at(reply.from_square) != chess.ROOK:
                continue
            for check, queen, target, lines in checking_discoveries(play(child, reply), chess.ROOK, chess.QUEEN):
                if check.to_square == move.from_square:
                    yield Explanation(
                        move, "knight_check_clears_rook_entry_to_unmask_queen_capture",
                        ("If the rook takes the knight, a checking rook enters the vacated square and uncovers the queen capture.",),
                        bindings=(("entry", move.from_square), ("queen", queen), ("opposing_queen", target)),
                        lines=tuple((move, reply, *line) for line in lines),
                    )


@rule()
def bishop_discovery_leaves_queen_en_prise(context):
    for check, rook, queen, lines in bishop_checks_unmasking_rook_capture_of_queen(context.board):
        yield Explanation(
            check, "bishop_discovery_leaves_queen_en_prise",
            ("The bishop checks while opening the rook's line to the opposing queen.",
             "The rook can take that queen after every legal check evasion."),
            bindings=(("bishop", check.to_square), ("rook", rook), ("opposing_queen", queen)),
            lines=lines,
        )


@rule(moves=moves_by(chess.KNIGHT, target=chess.BISHOP, check=True))
def knight_check_invites_queen_onto_discovery_file(context, moves):
    board = context.board
    color = board.turn
    enemy_queens = board.pieces_mask(chess.QUEEN, not color)
    for move in moves:
        square = chess.BB_SQUARES[move.to_square]
        child = context.child(move)
        for reply in child.generate_legal_captures(from_mask=enemy_queens, to_mask=square):
            for check, rook, queen, lines in bishop_checks_unmasking_rook_capture_of_queen(play(child, reply)):
                if queen == reply.to_square:
                    yield Explanation(
                        move, "knight_check_invites_queen_onto_discovery_file",
                        ("If the queen takes the checking knight, a bishop check opens the rook's line to that queen.",),
                        bindings=(("knight", move.to_square), ("bishop", check.from_square), ("rook", rook)),
                        lines=tuple((move, reply, *line) for line in lines),
                    )
