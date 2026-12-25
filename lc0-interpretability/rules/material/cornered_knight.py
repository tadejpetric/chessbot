"""Restrict a knight's exits and exploit the open file beside it."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, material_gain, play
from ..queries import moves_by
from ..registry import rule


def knight_exits(board, knight):
    """Split legal jumps by the balance of exchanges on the landing square."""
    safe, unsafe = [], []
    for jump in board.generate_legal_moves(from_mask=chess.BB_SQUARES[knight]):
        loss, line = exchange_on(play(board, jump), jump.to_square)
        if loss > material_gain(board, jump):
            unsafe.append((jump, *line))
        else:
            safe.append(jump)
    return safe, unsafe


def chase_and_check(board, push):
    """The chased knight has one safe retreat. It can then block a rook check."""
    target = chess.BB_PAWN_ATTACKS[board.turn][push.to_square] & board.pieces_mask(chess.KNIGHT, not board.turn)
    if not target:
        return
    child = play(board, push)
    if exchange_on(child, push.to_square)[0]:
        return
    for knight in chess.scan_forward(target):
        exits, losses = knight_exits(child, knight)
        if len(exits) != 1 or not losses or not chess.BB_SQUARES[exits[0].to_square] & chess.BB_BACKRANKS:
            continue
        retreat, = exits
        after = play(child, retreat)
        rank = chess.BB_RANKS[chess.square_rank(after.king(child.turn))]
        for check in after.generate_legal_moves(from_mask=after.rooks, to_mask=rank):
            if after.is_capture(check) or not after.gives_check(check):
                continue
            checked = play(after, check)
            if exchange_on(checked, check.to_square)[0]:
                continue
            between = chess.between(check.to_square, checked.king(checked.turn))
            for block in checked.generate_legal_moves(from_mask=chess.BB_SQUARES[retreat.to_square], to_mask=between):
                if not exchange_on(play(checked, block), block.to_square)[0]:
                    yield (push, retreat, check, block), losses


@rule(moves=moves_by(chess.PAWN, capture=False))
def drive_back_knight(context, moves):
    board = context.board
    if board.queens or not board.pieces_mask(chess.ROOK, board.turn):
        return
    for move in moves:
        for main, losses in chase_and_check(board, move):
            yield Explanation(move, "pawn_drives_knight_to_back_rank_before_rook_check",
                              ("Only a retreat to the back rank saves the knight locally. The rook can"
                               " invade with check and the same knight can interpose.",),
                              lines=(main, *((move, *line) for line in losses)))


@rule(moves=moves_by(chess.KING, capture=False))
def support_reentry(context, moves):
    board = context.board
    us = board.turn
    if board.queens or not board.pieces_mask(chess.ROOK, not us) or not board.pieces_mask(chess.KNIGHT, us):
        return
    for move in moves:
        # Stay on this rank and step toward a potential blocking square.
        if chess.square_rank(move.to_square) != chess.square_rank(move.from_square):
            continue
        supported = chess.BB_KING_ATTACKS[move.to_square] & ~chess.BB_KING_ATTACKS[move.from_square]
        child = context.child(move)
        for push in child.generate_legal_moves(from_mask=child.pawns, to_mask=~child.occupied):
            for main, _ in chase_and_check(child, push):
                block = main[-1]
                if not chess.BB_SQUARES[block.to_square] & supported:
                    continue
                blocked = child
                for step in main:
                    blocked = play(blocked, step)
                for capture in blocked.generate_legal_captures(from_mask=chess.BB_SQUARES[main[2].to_square],
                                                               to_mask=blocked.pawns):
                    after = play(blocked, capture)
                    for approach in after.generate_legal_moves(from_mask=after.kings):
                        to = approach.to_square
                        if (chess.square_distance(to, capture.to_square) < chess.square_distance(move.to_square, capture.to_square)
                                and chess.BB_KING_ATTACKS[to] & chess.BB_SQUARES[block.to_square]):
                            yield Explanation(move, "king_approaches_rook_entry_and_covers_knight_interposition",
                                              ("The king approaches the open file. If a pawn drives the knight"
                                               " back and a rook checks, the king guards the interposing knight"
                                               " and can approach the rook after it takes a pawn.",),
                                              lines=((move, *main, capture, approach),))
                            break


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False))
def take_last_exit(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_2 if us else chess.BB_RANK_7
    rooks = board.pieces_mask(chess.ROOK, not us) & home
    if board.queens or not rooks:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        if not (board.attackers_mask(not us, end) & rooks and board.attackers_mask(us, end) & board.bishops):
            continue
        child = context.child(move)
        if exchange_on(child, end)[0]:
            continue
        if board.is_check():
            # A king move leaves the back-rank knight with all its
            # other exits under enemy pawn control.
            alternatives = (chess.BB_KNIGHT_ATTACKS[start] & ~board.occupied_co[us] & ~chess.BB_SQUARES[end])
            if (not board.checkers_mask() & rooks or not alternatives
                    or not all(board.attackers_mask(not us, sq) & board.pawns
                               for sq in chess.scan_forward(alternatives))):
                continue
            yield Explanation(move, "knight_blocks_rook_check_before_pawn_control_confines_it",
                              ("The knight can block under bishop cover. An opposing pawn covers"
                               " all its other exits from the back rank.",), lines=((move,),))
        elif board.attackers_mask(not us, start) & rooks:
            safe, unsafe = knight_exits(board, start)
            if safe == [move] and unsafe:
                yield Explanation(move, "knight_leaves_rook_attack_by_only_safe_jump_under_bishop_cover",
                                  ("A rook attacks the knight on the back rank. Only the jump"
                                   " protected by the bishop avoids a losing exchange.",),
                                  lines=((move,), *unsafe))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def close_last_exit(context, moves):
    board = context.board
    us = board.turn
    rooks = board.pieces_mask(chess.ROOK, us)
    confined = board.pieces_mask(chess.KNIGHT, not us) & chess.BB_BACKRANKS
    if board.queens or board.is_check() or not confined or not rooks:
        return
    for move in moves:
        child = context.child(move)
        if child.is_check() or exchange_on(child, move.to_square)[0]:
            continue
        for knight in chess.scan_forward(confined):
            posts = board.attacks_mask(knight) & chess.BB_KNIGHT_ATTACKS[move.to_square] & ~child.occupied
            for post in chess.scan_forward(posts):
                if not board.attackers_mask(us, post) & rooks or not board.attackers_mask(not us, post) & board.bishops:
                    continue
                safe, unsafe = knight_exits(child, knight)
                if safe or len(unsafe) < 2:
                    continue
                before, _ = knight_exits(play(board, chess.Move.null()), knight)
                if before != [chess.Move(knight, post)]:
                    continue
                for line in unsafe:
                    if (len(line) >= 4 and line[0].to_square == post and line[1].from_square == move.to_square
                            and chess.BB_SQUARES[line[3].from_square] & rooks):
                        yield Explanation(move, "knight_joins_rook_to_cut_off_last_safe_jumping_square",
                                          ("The knight joins the rook against an exit covered by a bishop."
                                           " An exchange there now loses material, as do the other immediate"
                                           " moves of the back-rank knight.",),
                                          lines=tuple((move, *branch) for branch in unsafe))
