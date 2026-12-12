"""A rook screens a queen check or draws the defender of another piece."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, material_gain, play
from ..queries import in_check, moves_by
from ..registry import rule


def rook_screening_queen(board, queen, king):
    if not chess.BB_SQUARES[king] & chess.BB_DIAG_ATTACKS[queen][0]:
        return 0
    screen = chess.between(queen, king) & board.occupied
    if screen.bit_count() != 1:
        return 0
    return screen & board.pieces_mask(chess.ROOK, board.color_at(queen))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_prepares_rook_discovery(context, moves):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.ROOK, us):
        return
    king = board.king(not us)
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end] & chess.BB_DIAG_ATTACKS[king][0] or move in context.checking_moves:
            continue
        child = context.child(move)
        screen = rook_screening_queen(child, end, king)
        if not screen or context.captures_on_landing(move):
            continue
        rook = chess.lsb(screen)
        if not (child.attackers_mask(us, rook) & board.rooks and chess.square_distance(rook, king) == 1):
            continue
        passed = play(child, chess.Move.null())
        checks = [m for m in passed.generate_legal_moves(from_mask=screen)
                  if play(passed, m).checkers_mask() & chess.BB_SQUARES[end]]
        if len(checks) >= 2:
            yield Explanation(move, "queen_aligns_behind_doubled_rook_for_discovered_checks",
                              ("The queen lines up with the king behind the advanced rook."
                               " After a pass several rook moves would uncover check.",),
                              bindings=(("rook", rook), ("check", checks[0].to_square),
                                        ("other_check", checks[1].to_square)), lines=((move,),))


@rule(moves=moves_by(chess.KING, to_mask=chess.BB_CORNERS, capture=False))
def king_steps_off_queen_diagonal(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        for queen in board.pieces(chess.QUEEN, not us):
            screen = rook_screening_queen(board, queen, move.from_square)
            if screen and not chess.BB_DIAG_ATTACKS[queen][0] & chess.BB_SQUARES[move.to_square]:
                yield Explanation(move, "king_enters_corner_avoiding_rook_discovery_by_queen",
                                  ("The king steps off the diagonal where a rook move could expose a queen check.",),
                                  bindings=(("queen", queen), ("rook", chess.lsb(screen))), lines=((move,),))


def queen_capture_opens_rook_capture(board, take):
    """Cover every direct recapture of the queen by a rook on the back rank."""
    child = play(board, take)
    target = chess.BB_SQUARES[take.to_square]
    lines = []
    for back in child.generate_legal_captures(to_mask=target):
        if not chess.BB_SQUARES[back.from_square] & child.rooks & chess.BB_BACKRANKS:
            return ()
        after = play(child, back)
        for rook in chess.scan_forward(after.rooks & chess.BB_BACKRANKS & after.occupied_co[child.turn]):
            for win in after.generate_legal_captures(from_mask=after.rooks, to_mask=chess.BB_SQUARES[rook]):
                if not chess.between(win.from_square, rook) & chess.BB_SQUARES[back.from_square]:
                    continue
                if not any(play(after, win).generate_legal_captures(to_mask=chess.BB_SQUARES[rook])):
                    lines.append((take, back, win))
                    break
            else:
                continue
            break
        else:
            return ()
    return tuple(lines)


@rule(moves=moves_by(chess.QUEEN, target=chess.QUEEN))
def queen_trade_deflects_rook(context, moves):
    for move in moves:
        if lines := queen_capture_opens_rook_capture(context.board, move):
            yield Explanation(move, "queen_trade_deflects_rook_covering_other_rook_on_back_rank",
                              ("Taking the queen draws a rook off the back rank on any direct recapture."
                               " The other rook can then be taken without a recapture.",), lines=lines)


@rule(moves=moves_by(chess.ROOK, check=True, to_mask=chess.BB_BACKRANKS))
def check_before_taking_queen(context, moves):
    board = context.board
    us = board.turn
    for take in board.generate_legal_captures(from_mask=board.queens, to_mask=board.queens):
        if not board.attackers_mask(not us, take.to_square) & board.rooks:
            continue
        for move in moves:
            child = context.child(move)
            lines = []
            deflected = False
            for reply in child.legal_moves:
                after = play(child, reply)
                if not after.is_legal(take) or after.piece_type_at(take.to_square) != chess.QUEEN:
                    break
                captured = play(after, take)
                if not any(captured.generate_legal_captures(to_mask=chess.BB_SQUARES[take.to_square])):
                    if material_gain(child, reply) >= material_gain(after, take):
                        break
                    lines.append((move, reply, take))
                elif trades := queen_capture_opens_rook_capture(after, take):
                    if child.is_capture(reply):
                        break
                    lines.extend((move, reply, *line) for line in trades)
                    deflected = True
                else:
                    break
            else:
                if lines and deflected:
                    yield Explanation(move, "rook_check_leaves_queen_capture_or_back_rank_deflection_after_every_reply",
                                      ("After every evasion the queen can take the opposing queen."
                                       " Either there is no immediate recapture, or recapturing opens a rook capture"
                                       " on the back rank.",), lines=tuple(lines))


@rule(when=in_check)
def king_keeps_queen_guard(context):
    board = context.board
    us = board.turn
    if not board.checkers_mask() & board.rooks:
        return
    for rook_take in context.query(moves_by(chess.ROOK, target=chess.ROOK)):
        if not chess.BB_SQUARES[rook_take.to_square] & board.checkers_mask():
            continue
        alternative = context.child(rook_take)
        for queen in board.pieces(chess.QUEEN, us):
            if not board.attacks_mask(rook_take.from_square) & chess.BB_SQUARES[queen]:
                continue
            gain, line = exchange_on(alternative, queen)
            if gain <= material_gain(board, rook_take):
                continue
            for move in context.query(moves_by(chess.KING, capture=False)):
                if not exchange_on(context.child(move), queen)[0]:
                    yield Explanation(move, "king_evades_rook_check_preserving_rook_defense_of_queen",
                                      ("Capturing the checking rook would expose the queen."
                                       " A king move preserves the rook's ability to recapture on the queen's square.",),
                                      lines=((move,), (rook_take, *line)))
