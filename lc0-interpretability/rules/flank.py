"""Flank pawn advances and file openings."""

import chess

from .core import Explanation
from .geometry import play
from .opening import double_pawn_advances


EDGE_FILES = chess.BB_FILE_A | chess.BB_FILE_H
FLANK_FILES = chess.BB_ALL & ~(chess.BB_FILE_D | chess.BB_FILE_E)


def edge_pawn_advances_with_queen_recapture(context):
    board = context.board
    color = board.turn
    queens = board.pieces_mask(chess.QUEEN, color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    if not queens or not enemy_knights:
        return
    for landing, move in context.query(double_pawn_advances).items():
        if not chess.BB_SQUARES[landing] & EDGE_FILES:
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=enemy_knights, to_mask=chess.BB_SQUARES[landing]):
            recapture = next(play(child, take).generate_legal_captures(
                from_mask=queens, to_mask=chess.BB_SQUARES[landing]
            ), None)
            if recapture:
                yield Explanation(
                    move, "edge_pawn_advances_with_queen_recapture",
                    ("The edge pawn advances onto a knight's attack.",
                     "Taking the pawn would allow the queen to recapture the knight."),
                    bindings=(("pawn", landing), ("knight", take.from_square),
                              ("queen", recapture.from_square)),
                    lines=((move, take, recapture),),
                )


def rook_backed_edge_pawn_challenges_flank_pawn(context):
    board = context.board
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color) & EDGE_FILES
    opposing_pawns = board.pieces_mask(chess.PAWN, not color)
    if not rooks or not opposing_pawns:
        return
    for landing, move in context.query(double_pawn_advances).items():
        if not chess.BB_SQUARES[landing] & EDGE_FILES:
            continue
        targets = chess.BB_PAWN_ATTACKS[color][landing] & opposing_pawns
        if not targets:
            continue
        child = context.child(move)
        backing = child.attackers_mask(color, landing) & rooks & chess.BB_FILES[chess.square_file(landing)]
        if backing:
            yield Explanation(
                move, "rook_backed_edge_pawn_challenges_flank_pawn",
                ("A rook backs the edge pawn's advance against an opposing flank pawn.",),
                bindings=(("pawn", landing), ("target_pawn", chess.lsb(targets)), ("rook", chess.lsb(backing))),
                lines=((move,),),
            )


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


def edge_pawn_thrusts_against_knight_backed_bishop(board):
    color = board.turn
    forward = 8 if color else -8
    pawns = board.pieces_mask(chess.PAWN, color) & EDGE_FILES
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    queens = board.pieces_mask(chess.QUEEN, color)
    if not all((pawns, bishops, enemy_bishops, enemy_knights, queens)):
        return
    opposing_queens = board.pieces_mask(chess.QUEEN, not color)
    if any(board.attackers_mask(not color, queen) & opposing_queens for queen in chess.scan_forward(queens)):
        return
    for advance in board.generate_legal_moves(from_mask=pawns):
        source, target = advance.from_square, advance.to_square
        if target - source != forward:
            continue
        attacked_bishops = chess.BB_PAWN_ATTACKS[color][target] & enemy_bishops
        for exchange in board.generate_legal_captures(from_mask=bishops, to_mask=attacked_bishops):
            if not board.attackers_mask(color, exchange.from_square) & queens:
                continue
            knight_recapture = next(play(board, exchange).generate_legal_captures(
                from_mask=enemy_knights, to_mask=chess.BB_SQUARES[exchange.to_square]), None)
            if knight_recapture is None:
                continue
            child = play(board, advance)
            take = chess.Move(exchange.to_square, target)
            if take not in child.legal_moves:
                continue
            after_take = play(child, take)
            edge_pawns = board.pieces_mask(chess.PAWN, not color) & chess.BB_FILES[chess.square_file(source)]
            for recover in after_take.generate_legal_captures(
                    from_mask=chess.BB_SQUARES[exchange.from_square], to_mask=edge_pawns):
                if after_take.gives_check(recover) and not any(
                        play(after_take, recover).generate_legal_captures(to_mask=chess.BB_SQUARES[recover.to_square])):
                    yield (advance, take, recover), (exchange, knight_recapture)


def edge_pawn_thrust_with_bishop_countercheck(context):
    for thrust, exchange in edge_pawn_thrusts_against_knight_backed_bishop(context.board):
        advance, take, recover = thrust
        yield Explanation(
            advance, "edge_pawn_thrust_with_bishop_countercheck",
            ("The pawn attacks a bishop that a knight could recapture for.",
             "If the bishop takes the pawn, the queen-backed bishop can recover a pawn with check."),
            bindings=(("pawn", advance.to_square), ("opposing_bishop", take.from_square),
                      ("countercheck", recover.to_square)),
            lines=(thrust, exchange),
        )
        yield Explanation(
            exchange[0], "knight_recapture_keeps_king_shelter",
            ("The opponent can recapture with a knight and keep the king's shelter pawns in place.",),
            lines=(exchange,),
        )


def edge_pawn_leaves_bishop_countercheck_target(context):
    board = context.board
    if board.is_check():
        return
    opponent = board.copy(stack=False)
    opponent.turn = not board.turn
    opponent.ep_square = None
    forward = 8 if board.turn else -8
    for (advance, take, recover), exchange in edge_pawn_thrusts_against_knight_backed_bishop(opponent):
        source = recover.to_square
        move = chess.Move(source, source + forward)
        if move not in board.legal_moves or board.is_capture(move):
            continue
        child = context.child(move)
        if advance in child.legal_moves and take in play(child, advance).legal_moves:
            yield Explanation(
                move, "edge_pawn_leaves_bishop_countercheck_target",
                ("The pawn vacates the opposing bishop's capture square.",
                 "If the opposing edge pawn advances, the bishop can take it without exposing that pawn loss."),
                bindings=(("pawn", move.to_square), ("opposing_pawn", advance.from_square),
                          ("bishop", take.from_square)),
                lines=((move, advance, take),),
            )
            bishop_capture = chess.Move(exchange[0].to_square, exchange[0].from_square)
            if bishop_capture in board.legal_moves:
                yield Explanation(
                    bishop_capture, "knight_covers_shelter_bishop",
                    ("The knight can recapture if the opposing bishop takes, preserving the king's shelter pawns.",
                     "The edge-pawn move addresses the opposing bishop's countercheck."),
                    lines=((bishop_capture,), (move, advance, take)),
                )
