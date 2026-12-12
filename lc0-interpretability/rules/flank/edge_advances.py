"""Edge advances."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import EDGE_FILES, double_pawn_advances
from ..registry import rule


@rule(when=double_pawn_advances)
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


@rule(when=double_pawn_advances)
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


@rule(when=double_pawn_advances)
def rook_backed_edge_pawn_chases_queen_attacking_knight(context):
    board = context.board
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color) & EDGE_FILES
    queens = board.pieces_mask(chess.QUEEN, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    bishops = board.pieces_mask(chess.BISHOP, not color)
    if not all((rooks, queens, knights, bishops)):
        return
    for landing, move in context.query(double_pawn_advances).items():
        if not chess.BB_SQUARES[landing] & EDGE_FILES:
            continue
        targets = chess.BB_PAWN_ATTACKS[color][landing] & queens
        if not targets:
            continue
        child = context.child(move)
        target = chess.BB_SQUARES[landing]
        for take in child.generate_legal_captures(from_mask=targets, to_mask=target):
            pressured = board.attacks_mask(take.from_square) & knights
            if not any(board.attackers_mask(not color, knight) & bishops for knight in chess.scan_forward(pressured)):
                continue
            reply = next(play(child, take).generate_legal_captures(
                from_mask=rooks & chess.BB_FILES[chess.square_file(landing)], to_mask=target), None)
            if reply:
                yield Explanation(
                    move, "rook_backed_edge_pawn_chases_queen_attacking_knight",
                    ("The rook-backed pawn attacks the queen that is joining a bishop's pressure on the knight.",
                     "Taking the pawn lets the rook capture the queen."),
                    bindings=(("pawn", landing), ("queen", take.from_square), ("rook", reply.from_square)),
                    lines=((move, take, reply),),
                )


def has_hanging_piece(context):
    board = context.board
    color = board.turn
    pieces = board.occupied_co[color] & ~(board.pawns | board.kings)
    opponent = board.copy(stack=False)
    opponent.turn = not color
    opponent.ep_square = None
    return any(not any(play(opponent, take).generate_legal_captures(to_mask=chess.BB_SQUARES[take.to_square]))
               for take in opponent.generate_legal_captures(to_mask=pieces))


@rule()
def edge_pawn_restricts_shelter_pawn(context):
    board = context.board
    color = board.turn
    king = board.king(not color)
    if board.queens or king is None or board.is_check():
        return
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_home = chess.BB_RANK_7 if color else chess.BB_RANK_2
    shelter = board.pieces_mask(chess.PAWN, not color) & enemy_home
    forward = 8 if color else -8
    for move in board.generate_legal_moves(from_mask=pawns & EDGE_FILES):
        source, target = move.from_square, move.to_square
        if target - source != forward or abs(chess.square_file(king) - chess.square_file(target)) > 1:
            continue
        controlled = chess.BB_PAWN_ATTACKS[color][target]
        pawn_origins = (controlled << 8 if color else controlled >> 8) & shelter
        if not pawn_origins:
            continue
        child = context.child(move)
        if context.captures_on_landing(move):
            continue
        replies = tuple(child.generate_legal_moves(from_mask=pawn_origins))
        lines = []
        for reply in replies:
            after = play(child, reply)
            capture = next(after.generate_legal_captures(from_mask=chess.BB_SQUARES[target]), None)
            if not capture or (capture.to_square != reply.to_square and not after.is_en_passant(capture)):
                break
            lines.append((move, reply, capture))
        else:
            if lines and not context.query(has_hanging_piece):
                yield Explanation(
                    move, "edge_pawn_restricts_shelter_pawn",
                    ("Advancing the edge pawn lets it capture if the adjacent shelter pawn comes forward.",),
                    bindings=(("pawn", target), ("shelter_pawn", chess.lsb(pawn_origins))),
                    lines=tuple(lines),
                )


@rule(when=double_pawn_advances)
def shelter_edge_pawn_locks_opposing_pawn(context):
    board = context.board
    color = board.turn
    king = board.king(color)
    if board.queens or king is None:
        return
    home_rank = chess.BB_RANK_2 if color else chess.BB_RANK_7
    shelter = board.pieces_mask(chess.PAWN, color) & home_rank
    opposing_pawns = board.pieces_mask(chess.PAWN, not color)
    forward = 8 if color else -8
    for target, move in context.query(double_pawn_advances).items():
        if not chess.BB_SQUARES[target] & EDGE_FILES:
            continue
        if abs(chess.square_file(king) - chess.square_file(target)) != 1:
            continue
        opposing_square = target + forward
        if not opposing_pawns & chess.BB_SQUARES[opposing_square]:
            continue
        cover = chess.BB_PAWN_ATTACKS[color][target]
        if not any(abs(chess.square_file(pawn) - chess.square_file(target)) == 1
                   for pawn in chess.scan_forward(shelter)):
            continue
        if not context.captures_on_landing(move):
            yield Explanation(
                move, "shelter_edge_pawn_locks_opposing_pawn",
                ("The double advance stops the opposing edge pawn and controls the adjacent square.",),
                bindings=(("pawn", target), ("blocked_pawn", opposing_square), ("covered_square", chess.lsb(cover))),
                lines=((move,),),
            )
