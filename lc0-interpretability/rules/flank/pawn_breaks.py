"""Pawn breaks."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, EDGE_FILES, FLANK_FILES, moves_by
from ..registry import rule


@rule()
def flank_pawn_escapes_pawn_and_attacks_minor(context):
    board = context.board
    color = board.turn
    forward = 8 if color else -8
    pawns = board.pieces_mask(chess.PAWN, color) & FLANK_FILES
    edge_pawns = board.pieces_mask(chess.PAWN, not color) & EDGE_FILES
    enemy_minors = (board.knights | board.bishops) & board.occupied_co[not color]
    if not edge_pawns or not enemy_minors:
        return
    for move in board.generate_legal_moves(from_mask=pawns):
        source, landing = move.from_square, move.to_square
        if landing - source != forward:
            continue
        attackers = board.attackers_mask(not color, source) & edge_pawns
        targets = chess.BB_PAWN_ATTACKS[color][landing] & enemy_minors
        if attackers and targets:
            yield Explanation(
                move, "flank_pawn_escapes_pawn_and_attacks_minor",
                ("The flank pawn escapes the edge pawn's attack and attacks a minor piece.",),
                bindings=(("pawn", landing), ("attacking_pawn", chess.lsb(attackers)),
                          ("minor_piece", chess.lsb(targets))),
                lines=((move,),),
            )


@rule()
def knight_backed_edge_capture_opens_rook_file(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color) & EDGE_FILES
    opposing_pawns = board.pieces_mask(chess.PAWN, not color)
    rooks = board.pieces_mask(chess.ROOK, color) & EDGE_FILES
    knights = board.pieces_mask(chess.KNIGHT, color)
    if not rooks or not knights:
        return
    for move in board.generate_legal_captures(from_mask=pawns, to_mask=opposing_pawns):
        file = chess.BB_FILES[chess.square_file(move.from_square)]
        backing = board.attackers_mask(color, move.from_square) & rooks & file
        if not backing:
            continue
        child = context.child(move)
        support = child.attackers_mask(color, move.to_square) & knights
        for rook in chess.scan_forward(backing):
            if support and (child.attacks_mask(rook) & file) & ~board.attacks_mask(rook):
                yield Explanation(
                    move, "knight_backed_edge_capture_opens_rook_file",
                    ("A knight guards the capturing pawn, and the capture opens the rook's edge file.",),
                    bindings=(("pawn", move.to_square), ("knight", chess.lsb(support)), ("rook", rook)),
                    lines=((move,),),
                )
                if board.is_check():
                    continue
                passed = play(board, chess.Move.null())
                reverse = chess.Move(move.to_square, move.from_square)
                if not passed.is_legal(reverse):
                    continue
                after = play(passed, reverse)
                square = chess.BB_SQUARES[move.from_square]
                recaptures = tuple(after.generate_legal_captures(to_mask=square))
                if recaptures != (chess.Move(rook, move.from_square),):
                    continue
                taken = play(after, recaptures[0])
                if any(taken.generate_legal_captures(from_mask=taken.pieces_mask(chess.BISHOP, not color),
                                                     to_mask=square)):
                    yield Explanation(
                        move, "edge_pawn_captures_to_prevent_exchange_loss",
                        ("Taking the flank pawn prevents it from taking first under bishop cover.",
                         "The rook would be the only recapturer and could be taken by the bishop."),
                        bindings=(("rook", rook), ("edge_pawn", move.from_square)),
                        lines=((move,),),
                    )


@rule(moves=moves_by(chess.PAWN))
def pawn_leaves_knight_attack_under_knight_cover(context, moves):
    board = context.board
    color = board.turn
    forward = 8 if color else -8
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    if not knights or not enemy_knights:
        return
    for move in moves:
        source, target = move.from_square, move.to_square
        if target - source != forward:
            continue
        attacking = board.attackers_mask(not color, source) & enemy_knights
        cover = chess.BB_KNIGHT_ATTACKS[target] & knights
        if not attacking or not cover or chess.BB_KNIGHT_ATTACKS[target] & enemy_knights:
            continue
        child = context.child(move)
        target_mask = chess.BB_SQUARES[target]
        captures = tuple(child.generate_legal_captures(to_mask=target_mask))
        lines = []
        for take in captures:
            if not chess.BB_SQUARES[take.from_square] & enemy_pawns:
                break
            recapture = next(play(child, take).generate_legal_captures(from_mask=cover, to_mask=target_mask), None)
            if not recapture:
                break
            lines.append((move, take, recapture))
        else:
            yield Explanation(
                move, "pawn_leaves_knight_attack_under_knight_cover",
                ("The pawn advances away from an opposing knight and receives support from a friendly knight.",),
                bindings=(("pawn", target), ("attacking_knight", chess.lsb(attacking)),
                          ("covering_knight", chess.lsb(cover))),
                lines=tuple(lines) or ((move,),),
            )


def rook_backed_pawn_breaks(board):
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    rooks = board.pieces_mask(chess.ROOK, color)
    forward = 8 if color else -8
    for move in board.generate_legal_moves(from_mask=pawns):
        target = move.to_square
        if target - move.from_square != 2 * forward:
            continue
        if not (chess.BB_PAWN_ATTACKS[color][target] & enemy_pawns):
            continue
        child = play(board, move)
        rook = child.attackers_mask(color, target) & rooks & chess.BB_FILES[chess.square_file(target)]
        if rook:
            yield move, child, chess.lsb(rook)


@rule(moves=moves_by(chess.PAWN))
def pawn_prepares_rook_backed_break(context, moves):
    board = context.board
    color = board.turn
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    if not all((board.pieces_mask(chess.ROOK, color), enemy_rooks, knights)):
        return
    contested = chess.SquareSet(pawn for pawn in chess.scan_forward(enemy_pawns)
                               if board.attackers_mask(color, pawn) & knights
                               and board.attackers_mask(not color, pawn) & enemy_rooks)
    if not contested:
        return
    forward = 8 if color else -8
    for move in moves:
        if move.to_square - move.from_square != forward:
            continue
        continuation = play(board, move)
        if continuation.is_check():
            continue
        continuation.turn = color
        for advance, child, rook in rook_backed_pawn_breaks(continuation):
            if not any(chess.square_file(pawn) == chess.square_file(advance.to_square) for pawn in contested):
                continue
            target = chess.BB_SQUARES[advance.to_square]
            take_back = chess.Move(move.to_square, advance.to_square)
            if not chess.BB_PAWN_ATTACKS[color][move.to_square] & target:
                continue
            if any(take_back in play(child, capture).legal_moves
                   for capture in child.generate_legal_captures(from_mask=enemy_pawns, to_mask=target)):
                yield Explanation(
                    move, "pawn_prepares_rook_backed_break",
                    ("The pawn prepares to recapture on the square of a rook-backed pawn break.",
                     "On the break file, the opposing rook already covers a pawn attacked by a knight."),
                    bindings=(("supporting_pawn", move.to_square), ("break_square", advance.to_square),
                              ("rook", rook)),
                    lines=((move,),),
                )


@rule()
def pawn_break_with_rook_and_pawn_support(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    if not board.pieces_mask(chess.ROOK, color):
        return
    for move, child, rook in rook_backed_pawn_breaks(board):
        target = chess.BB_SQUARES[move.to_square]
        lines = []
        for take in child.generate_legal_captures(from_mask=enemy_pawns, to_mask=target):
            reply = next(play(child, take).generate_legal_captures(from_mask=pawns, to_mask=target), None)
            if reply:
                lines.append((move, take, reply))
        if lines:
            yield Explanation(
                move, "pawn_break_with_rook_and_pawn_support",
                ("The rook backs the advance and another pawn can recapture on the break square.",),
                bindings=(("break_square", move.to_square), ("rook", rook)),
                lines=tuple(lines),
            )


@rule()
def central_pawn_captures_to_open_knight_square(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    if not knights or not enemy_knights:
        return
    central_pawns = pawns & CENTER
    flank_pawns = pawns & FLANK_FILES
    for move in board.generate_legal_captures(from_mask=central_pawns, to_mask=enemy_pawns):
        source, target = move.from_square, move.to_square
        knight = chess.BB_KNIGHT_ATTACKS[source] & knights
        if not knight:
            continue
        target_mask = chess.BB_SQUARES[target]
        if not any(board.generate_legal_captures(from_mask=flank_pawns, to_mask=target_mask)):
            continue
        child = context.child(move)
        if child.attackers_mask(not color, source):
            continue
        if not any(child.generate_legal_captures(from_mask=enemy_pawns, to_mask=target_mask)):
            continue
        for take in child.generate_legal_captures(from_mask=enemy_knights, to_mask=target_mask):
            for reply in play(child, take).generate_legal_captures(from_mask=flank_pawns, to_mask=target_mask):
                yield Explanation(
                    move, "central_pawn_captures_to_open_knight_square",
                    ("The central pawn clears a square for its knight and leaves the flank pawn in place.",
                     "If the opposing knight captures, the flank pawn can take it back."),
                    bindings=(("knight", chess.lsb(knight)), ("cleared_square", source),
                              ("flank_pawn", reply.from_square)),
                    lines=((move, take, reply),),
                )
