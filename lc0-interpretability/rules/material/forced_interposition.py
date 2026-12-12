"""A queen forces a block, then uses a knight tempo to dislodge the king."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


def queen_pins_minor(board):
    """The king currently guards the pinned interposer against QxB or QxN."""
    us = board.turn
    king = board.king(not us)
    for queen in board.pieces(chess.QUEEN, us):
        ray = chess.between(queen, king)
        piece = ray & board.occupied
        if (piece.bit_count() == 1 and piece & (board.bishops | board.knights)
                and piece & board.occupied_co[not us] & chess.BB_KING_ATTACKS[king]):
            yield queen, chess.lsb(piece)


def clean_capture(board, move):
    return not any(play(board, move).generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square]))


def checking_routes(board, queen, target, knight):
    """From knight cover, check the king away from its pinned piece."""
    king = board.king(not board.turn)
    squares = chess.BB_KNIGHT_ATTACKS[knight] & chess.BB_KING_ATTACKS[king] & chess.BB_KING_ATTACKS[target]
    for check in board.generate_legal_moves(from_mask=chess.BB_SQUARES[queen], to_mask=squares & ~board.occupied):
        checked = play(board, check)
        take = chess.Move(check.to_square, target)
        lines = []
        for escape in checked.legal_moves:
            after = play(checked, escape)
            if escape.from_square == target or not after.is_legal(take) or not clean_capture(after, take):
                break
            lines.append((check, escape, take))
        else:
            if lines:
                yield tuple(lines)


def knight_tempo_lines(board, move, queen, target):
    """Cover every reply. A queen can also escape the knight onto another attack."""
    child = play(board, move)
    lines = []
    used_check = False
    for reply in child.legal_moves:
        if reply.to_square in (queen, move.to_square):
            return ()
        after = play(child, reply)
        takes = after.generate_legal_captures(to_mask=after.queens)
        take = next((capture for capture in takes if clean_capture(after, capture)), None)
        if take:
            lines.append((move, reply, take))
            continue
        if reply.from_square == target:
            return ()
        route = next(checking_routes(after, queen, target, move.to_square), None)
        if not route:
            return ()
        used_check = True
        lines.extend((move, reply, *line) for line in route)
    return tuple(lines) if used_check else ()


def knight_tempos(board):
    """Attack the queen while gaining control of a checking square by the king."""
    us = board.turn
    enemy = board.pieces_mask(chess.QUEEN, not us)
    if not enemy:
        return
    for queen, target in queen_pins_minor(board):
        near = chess.BB_KING_ATTACKS[board.king(not us)] & chess.BB_KING_ATTACKS[target]
        for move in board.generate_legal_moves(from_mask=board.knights):
            attacks = chess.BB_KNIGHT_ATTACKS[move.to_square]
            if not (attacks & enemy and attacks & near):
                continue
            lines = knight_tempo_lines(board, move, queen, target)
            if lines:
                yield target, lines


@rule(moves=moves_by(chess.QUEEN, check=True))
def queen_forces_block(context, moves):
    board = context.board
    us = board.turn
    if not (board.pieces_mask(chess.KNIGHT, us) and board.pieces_mask(chess.QUEEN, not us)):
        return
    for move in moves:
        child = context.child(move)
        replies = tuple(child.legal_moves)
        if len(replies) != 1 or child.piece_type_at(replies[0].from_square) not in (chess.BISHOP, chess.KNIGHT):
            continue
        reply, = replies
        if child.is_capture(reply):
            continue
        for target, lines in knight_tempos(play(child, reply)):
            if target == reply.to_square:
                yield Explanation(move, "queen_check_forces_block_for_knight_tempo",
                                  ("A minor piece must block the queen check. A knight attack on the opposing queen"
                                   " then forces a capture of the queen or the blocking piece.",),
                                  bindings=(("block", target), ("knight", lines[0][0].to_square)),
                                  lines=tuple((move, reply, *line) for line in lines))


@rule(moves=moves_by(chess.KNIGHT))
def knight_sets_up_check(context, moves):
    board = context.board
    if not board.pieces_mask(chess.QUEEN, board.turn):
        return
    for target, lines in knight_tempos(board):
        yield Explanation(lines[0][0], "knight_attacks_queen_covering_check_to_win_pinned_piece",
                          ("The knight attacks the queen and covers a checking square."
                           " Every reply allows a queen capture or a check followed by capture of the pinned piece."
                           " Neither capture allows an immediate recapture.",),
                          bindings=(("pinned", target),), lines=lines)


@rule(moves=moves_by(chess.QUEEN, check=True))
def queen_checks_guard_away(context, moves):
    board = context.board
    for queen, target in queen_pins_minor(board):
        for knight in board.pieces(chess.KNIGHT, board.turn):
            for lines in checking_routes(board, queen, target, knight):
                yield Explanation(lines[0][0], "knight_backed_queen_check_drives_king_off_pinned_piece",
                                  ("The queen checks from knight cover."
                                   " Every evasion leaves the pinned piece open to capture without a recapture.",),
                                  bindings=(("knight", knight), ("target", target)), lines=lines)
