"""Discoveries."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


def bishop_checks_unmasking_rook_capture_of_queen(board):
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    queens = board.pieces(chess.QUEEN, not color)
    for queen in queens:
        file = chess.BB_FILES[chess.square_file(queen)]
        for rook in chess.scan_forward(rooks & file):
            screen = chess.between(rook, queen) & board.occupied
            if screen.bit_count() != 1 or not screen & bishops:
                continue
            for check in board.generate_legal_moves(from_mask=screen):
                if not board.gives_check(check):
                    continue
                child = play(board, check)
                capture = chess.Move(rook, queen)
                lines = []
                for reply in child.legal_moves:
                    if reply.from_square == queen or capture not in play(child, reply).legal_moves:
                        break
                    lines.append((check, reply, capture))
                else:
                    if lines:
                        yield check, rook, queen, tuple(lines)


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
