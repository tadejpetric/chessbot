"""Preparing advances on either wing with a fixed center."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, EDGE_FILES, double_pawn_advances, moves_by
from ..registry import rule


def locked_center(context):
    board = context.board
    return (board.pieces_mask(chess.PAWN, chess.WHITE) << 8
            & board.pieces_mask(chess.PAWN, chess.BLACK) & CENTER)


def potential_exchange(board, push, from_mask, reply_mask):
    """Enumerate both captures after an advance on a contested square."""
    if not board.is_legal(push):
        return
    target = chess.BB_SQUARES[push.to_square]
    after = play(board, push)
    for take in after.generate_legal_captures(from_mask=from_mask, to_mask=target):
        for back in play(after, take).generate_legal_captures(from_mask=reply_mask, to_mask=target):
            yield take, back


@rule(when=locked_center)
def back_pawn_lever(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    enemy = board.pieces_mask(chess.PAWN, not us)
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    for target, push in context.query(double_pawn_advances).items():
        if chess.BB_SQUARES[target] & CENTER:
            continue
        if not (board.attackers_mask(not us, target) & enemy & CENTER
                and board.attackers_mask(us, target) & own & ~CENTER):
            continue
        file = chess.BB_FILES[chess.square_file(target)]
        for move in context.query(moves_by(chess.ROOK, to_mask=file & home, capture=False)):
            child = context.child(move)
            if child.is_check() or context.captures_on_landing(move):
                continue
            turn = play(child, chess.Move.null())
            for take, back in potential_exchange(turn, push, enemy & CENTER, own & ~CENTER):
                result = play(play(play(turn, push), take), back)
                if result.attackers_mask(us, target) & chess.BB_SQUARES[move.to_square]:
                    yield Explanation(move, "rook_backs_flank_recapture_after_break_in_locked_center",
                                      ("After a double pawn advance, a central capture and"
                                       " a flank recapture leave a new pawn under the rook's protection.",),
                                      bindings=(("break", target), ("recapture_from", back.from_square)))


@rule(when=locked_center)
def fight_for_flank(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    enemy = board.pieces_mask(chess.PAWN, not us)
    for move in context.query(moves_by(chess.PAWN, capture=False)):
        start, end = move.from_square, move.to_square
        targets = chess.BB_PAWN_ATTACKS[us][end] & enemy
        backs = chess.BB_PAWN_ATTACKS[us][end] & own
        if chess.BB_SQUARES[end] & EDGE_FILES:
            for pawn in chess.scan_forward(backs):
                attacker = board.attackers_mask(not us, pawn) & enemy & EDGE_FILES
                if attacker and not board.attackers_mask(us, pawn) & own:
                    yield Explanation(move, "edge_pawn_backs_attacked_flank_pawn_in_locked_center",
                                      ("The edge pawn adds pawn cover to a pawn attacked from the edge."
                                       " Both sides have blocked central pawns.",),
                                      bindings=(("pawn", pawn), ("attacker", chess.lsb(attacker))))
            if abs(end - start) == 16:
                front = chess.BB_SQUARES[end + (8 if us else -8)]
                if front & board.occupied or not board.pieces_mask(chess.ROOK, us) & chess.BB_FILES[chess.square_file(end)]:
                    continue
                if chess.BB_PAWN_ATTACKS[us][chess.lsb(front)] & enemy:
                    yield Explanation(move, "edge_double_push_prepares_attack_on_flank_pawn",
                                      ("A second step would attack a flank pawn from the edge.",))
                if targets:
                    yield Explanation(move, "edge_double_push_attacks_flank_while_center_locked",
                                      ("A double push challenges an opposing pawn away from the closed center.",))
            continue
        if not board.attackers_mask(us, end) & own:
            continue
        if targets.bit_count() == 2:
            for victim in chess.scan_forward(targets):
                sliders = board.attackers_mask(us, victim) & board.rooks
                if sliders:
                    yield from open_lines_after_pawn_fork(context, move, victim, sliders)


def open_lines_after_pawn_fork(context, move, victim, sliders):
    """Allow a local pawn loss if the exchanges open files and diagonals."""
    board = context.board
    us = board.turn
    end = move.to_square
    mask = chess.BB_SQUARES[end]
    child = context.child(move)
    for take, back in potential_exchange(board, move, chess.BB_SQUARES[victim], board.pawns):
        taken = play(child, take)
        for check in taken.generate_legal_moves(from_mask=sliders & board.rooks):
            if (taken.gives_check(check)
                    and chess.between(check.from_square, check.to_square) & chess.BB_SQUARES[victim]):
                yield Explanation(move, "pawn_fork_opens_rook_check_after_capture",
                                  ("The pawn hits two pawns. A capture off the rook's file"
                                   " lets the rook enter with check.",), lines=((move, take, check),))
                break
        exchanged = play(taken, back)
        for reply in exchanged.generate_legal_captures(from_mask=board.knights, to_mask=mask):
            after = play(exchanged, reply)
            for bishop in after.generate_legal_moves(from_mask=board.bishops,
                                                       to_mask=chess.BB_SQUARES[back.from_square]):
                attack = play(after, bishop)
                if attack.attacks_mask(bishop.to_square) & mask and not exchange_on(attack, bishop.to_square)[0]:
                    yield Explanation(move, "pawn_fork_clears_bishop_attack_on_recapturing_knight",
                                      ("After both pawn captures the knight can win a pawn."
                                       " The supporting pawn has cleared a square for a bishop to attack it.",),
                                      lines=((move, take, back, reply, bishop),))


@rule(when=locked_center)
def cover_doubled_pawn(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    # Locate the advanced member from its rear support on the same file.
    front = CENTER & own & ((own >> 8) if not us else (own << 8))
    if not front:
        return
    for move in context.query(moves_by(chess.KNIGHT, capture=False)):
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & own & ~board.attacks_mask(move.from_square)
        if targets & front and targets.bit_count() >= 2 and not context.captures_on_landing(move):
            yield Explanation(move, "knight_covers_doubled_center_pawn_and_flank",
                              ("The knight adds cover both to the leading doubled pawn in the center"
                               " and to another pawn.",), bindings=(("front", chess.lsb(front & targets)),))
    for move in context.query(moves_by(chess.BISHOP, capture=False)):
        end = move.to_square
        child = context.child(move)
        if not child.attacks_mask(end) & front or context.captures_on_landing(move):
            continue
        if child.attackers_mask(us, end) & own:
            yield Explanation(move, "bishop_backs_doubled_center_pawn_from_pawn_cover",
                              ("The bishop on a protected square reinforces the front doubled pawn.",))
        if (child.attackers_mask(us, end) & board.queens
                and chess.BB_SQUARES[end] & chess.BB_FILE_D):
            yield Explanation(move, "queen_backed_bishop_defends_doubled_center_pawn",
                              ("The bishop reinforces the front doubled pawn from a square"
                               " defended by the queen.",))


@rule(when=locked_center)
def flank_rook_choices(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    enemy = board.pieces_mask(chess.PAWN, not us)
    locked = own & ((enemy >> 8) if us else (enemy << 8)) & EDGE_FILES
    for move in context.query(moves_by(chess.ROOK, capture=False)):
        start, end = move.from_square, move.to_square
        file = chess.BB_FILES[chess.square_file(start)]
        if not file & EDGE_FILES or context.captures_on_landing(move):
            continue
        child = context.child(move)
        if file & locked and child.attacks_mask(end) & enemy & chess.BB_FILES[chess.square_file(end)]:
            yield Explanation(move, "rook_leaves_locked_edge_file_to_attack_pawn",
                              ("The rook leaves a file blocked by opposing edge pawns"
                               " to attack an enemy pawn along its new file.",))
        if not file & chess.BB_SQUARES[end]:
            continue
        for pawn in chess.scan_forward(child.attacks_mask(end) & own & file):
            attackers = board.attackers_mask(not us, pawn) & enemy
            guards = child.attacks_mask(end) & board.pieces_mask(chess.BISHOP, us)
            if attackers and guards:
                yield Explanation(move, "rook_lifts_under_attacked_pawn_to_cover_fianchetto_bishop",
                                  ("The rook stays behind the challenged edge pawn and defends"
                                   " the bishop alongside it.",),
                                  bindings=(("pawn", pawn), ("bishop", chess.lsb(guards))))


@rule(when=locked_center)
def queen_on_break_diagonal(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    enemy = board.pieces_mask(chess.PAWN, not us)
    king = board.king(not us)
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    for move in context.query(moves_by(chess.QUEEN, capture=False)):
        start, end = move.from_square, move.to_square
        child = context.child(move)
        if context.captures_on_landing(move):
            continue
        targets = child.attacks_mask(end)
        if chess.BB_SQUARES[end] & second:
            third = chess.BB_RANK_3 if us else chess.BB_RANK_6
            center = targets & own & CENTER
            screen = targets & board.pieces_mask(chess.KNIGHT, us) & third & chess.BB_FILE_E
            if ((center or screen) and targets & own & chess.BB_FILE_D
                    and targets & (chess.BB_FILE_H if chess.square_file(king) >= 4 else chess.BB_FILE_A)
                    & (chess.BB_RANK_5 if us else chess.BB_RANK_4)):
                yield Explanation(move, "queen_backs_locked_center_and_reaches_wing",
                                  ("The queen covers the d-pawn and a central pawn or knight"
                                   " with a clear diagonal to the opposite wing.",))
        if (chess.BB_SQUARES[start] & EDGE_FILES
                and targets & own & EDGE_FILES and chess.square_file(king) == chess.square_file(end)):
            cover = targets & board.pieces_mask(chess.KNIGHT, not us)
            if cover:
                yield Explanation(move, "queen_targets_knight_on_king_file_and_guards_edge",
                                  ("The queen leaves the edge file to aim at the knight in front"
                                   " of the king while guarding the edge pawn.",),
                                  bindings=(("knight", chess.lsb(cover)),))
        if (targets & enemy & chess.BB_KING_ATTACKS[king]
                and targets & own & EDGE_FILES and targets & own & CENTER):
            yield Explanation(move, "queen_targets_shelter_while_backing_locked_center",
                              ("The queen simultaneously covers a central pawn and an edge pawn"
                               " and pressures the opposing king's shelter.",))


@rule(when=locked_center)
def bishop_allows_knight_fork(context):
    """Cover which disappears with tempo when the knight attacks both."""
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us) & CENTER
    knights = board.pieces_mask(chess.KNIGHT, not us)
    if not own or not knights:
        return
    for move in context.query(moves_by(chess.BISHOP, capture=False)):
        start, end = move.from_square, move.to_square
        child = context.child(move)
        for pawn in chess.scan_forward(child.attacks_mask(end) & own & ~board.attacks_mask(start)):
            entries = chess.BB_KNIGHT_ATTACKS[pawn] & chess.BB_KNIGHT_ATTACKS[end] & ~child.occupied
            for fork in child.generate_legal_moves(from_mask=knights, to_mask=entries):
                after = play(child, fork)
                if exchange_on(after, fork.to_square)[0]:
                    continue
                retreat = chess.Move(end, start)
                if not after.is_legal(retreat):
                    continue
                returned = play(after, retreat)
                capture = chess.Move(fork.to_square, pawn)
                if returned.is_legal(capture):
                    yield Explanation(move, "knight_can_attack_new_bishop_guard_and_center_pawn",
                                      ("A knight can attack both the new bishop guard and the central pawn."
                                       " Returning the bishop permits the knight to take the pawn.",),
                                      lines=((move, fork, retreat, capture),))
