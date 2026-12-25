"""Center advances."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, double_pawn_advances, moves_by
from ..registry import rule


@rule(when=double_pawn_advances)
def supported_center_pawn_advance(context):
    board = context.board
    color = board.turn
    rear_rank = chess.BB_RANK_1 if color else chess.BB_RANK_8
    bishops = board.pieces(chess.BISHOP, color)
    heavy_pieces = board.pieces(chess.ROOK, color) | board.pieces(chess.QUEEN, color)
    for target, move in context.query(double_pawn_advances).items():
        if not chess.BB_SQUARES[target] & CENTER:
            continue
        source = move.from_square
        child = context.child(move)
        support = child.attackers(color, target) & heavy_pieces & rear_rank
        support &= chess.BB_FILES[chess.square_file(target)]
        if not support:
            continue
        for bishop in board.attackers(color, source) & bishops:
            diagonal = chess.ray(bishop, source)
            opened = (child.attacks(bishop) - board.attacks(bishop)) & diagonal
            if opened:
                yield Explanation(
                    move, "supported_center_pawn_advance",
                    ("The pawn claims a central square under rook or queen support from behind.",
                     "Vacating its starting square opens a friendly bishop diagonal."),
                    bindings=(("pawn_start", source), ("center", target),
                              ("bishop", bishop), ("support", next(iter(support)))),
                )


@rule(when=double_pawn_advances)
def pawn_meets_opposing_center_pawn(context):
    board = context.board
    color = board.turn
    forward = 8 if color else -8
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    for landing, move in context.query(double_pawn_advances).items():
        if not chess.BB_SQUARES[landing] & CENTER:
            continue
        opposing_square = landing + forward
        if chess.BB_SQUARES[opposing_square] & enemy_pawns & CENTER:
            if any(context.child(move).generate_legal_ep()):
                continue
            yield Explanation(
                move, "pawn_meets_opposing_center_pawn",
                ("A two-square advance puts the pawn directly in front of an opposing central pawn.",),
                bindings=(("pawn", landing), ("opposing_pawn", opposing_square)),
                lines=((move,),),
            )


@rule(moves=moves_by(chess.PAWN, from_mask=CENTER, to_mask=CENTER))
def attacked_center_pawn_advances_against_knight(context, moves):
    board = context.board
    color = board.turn
    knights = board.pieces_mask(chess.KNIGHT, not color)
    forward = 8 if color else -8
    for move in moves:
        source, landing = move.from_square, move.to_square
        if landing - source != forward:
            continue
        attackers = chess.BB_KNIGHT_ATTACKS[source] & knights
        counterattack = chess.BB_PAWN_ATTACKS[color][landing] & attackers
        if not counterattack:
            continue
        # A pawn in the middle of a chain already has pawn protection.
        # Advancing it also gives up the guard of the next link.
        pawns = board.pieces_mask(chess.PAWN, color)
        if (board.attackers_mask(color, source) & pawns
                and chess.BB_PAWN_ATTACKS[color][source] & pawns & CENTER):
            continue
        if context.captures_on_landing(move):
            continue
        yield Explanation(
            move, "attacked_center_pawn_advances_against_knight",
            ("The pawn steps out of the knight's attack and attacks it in turn.",
             "The opponent has no immediate legal capture of the advancing pawn."),
            bindings=(("pawn", landing), ("knight", chess.lsb(counterattack))),
            lines=((move,),),
        )


@rule(moves=moves_by(chess.PAWN, from_mask=CENTER, to_mask=CENTER))
def pawn_advances_when_knight_defender_is_pinned(context, moves):
    board = context.board
    color = board.turn
    forward = 8 if color else -8
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    if not knights or not enemy_pawns:
        return
    for move in moves:
        source, target = move.from_square, move.to_square
        if target - source != forward or not board.attackers_mask(not color, source) & enemy_pawns:
            continue
        defenders = board.attackers_mask(color, source)
        if not defenders or defenders & ~knights:
            continue
        if any(not board.is_pinned(color, knight) for knight in chess.scan_forward(defenders)):
            continue
        child = context.child(move)
        support = child.attackers_mask(color, target) & pawns
        if support and not context.captures_on_landing(move):
            yield Explanation(
                move, "pawn_advances_when_knight_defender_is_pinned",
                ("The pawn leaves an opposing pawn's attack and advances under pawn cover.",
                 "A pin prevents the knight from recapturing on the pawn's original square."),
                bindings=(("pawn", target), ("pinned_knight", chess.lsb(defenders)), ("supporting_pawn", chess.lsb(support))),
                lines=((move,),),
            )


@rule(when=double_pawn_advances)
def pawn_prepares_queen_backed_center_break(context):
    board = context.board
    color = board.turn
    enemy_home = chess.BB_RANK_8 if color else chess.BB_RANK_1
    enemy_pawns = board.pieces_mask(chess.PAWN, not color) & CENTER
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color) & ~enemy_home
    if not enemy_pawns or not enemy_knights:
        return
    step = 8 if color else -8
    pawns = board.pieces_mask(chess.PAWN, color)
    queen = board.pieces_mask(chess.QUEEN, color)
    for square, advance in context.query(double_pawn_advances).items():
        target = chess.BB_SQUARES[square]
        file = chess.BB_FILES[chess.square_file(advance.from_square)]
        child = context.child(advance)
        if not target & CENTER or not child.attackers_mask(color, advance.to_square) & queen & file:
            continue
        contested = child.attackers_mask(not color, advance.to_square) & enemy_pawns
        for move in board.generate_legal_moves(from_mask=pawns):
            if (move.from_square == advance.from_square or move.to_square - move.from_square != step
                    or not chess.BB_PAWN_ATTACKS[color][move.to_square] & target or not contested):
                continue
            ready = context.child(move)
            if ready.is_check():
                continue
            turn = play(ready, chess.Move.null())
            if not turn.is_legal(advance):
                continue
            after = play(turn, advance)
            recapture = chess.Move(move.to_square, advance.to_square)
            for take in after.generate_legal_captures(from_mask=contested, to_mask=target):
                if play(after, take).is_legal(recapture):
                    yield Explanation(
                        move, "pawn_prepares_queen_backed_center_break",
                        ("The pawn supplies a recapture for the queen-backed central advance.",),
                        bindings=(("break_square", advance.to_square), ("attacking_pawn", take.from_square)),
                        lines=((move,),),
                    )


@rule(moves=moves_by(chess.PAWN))
def pawn_covers_knight_entry_and_supports_center(context, moves):
    board = context.board
    color = board.turn
    king = board.king(color)
    if king is None:
        return
    step = 8 if color else -8
    pawns = board.pieces_mask(chess.PAWN, color)
    opposing_knights = board.pieces_mask(chess.KNIGHT, not color)
    for move in moves:
        target = move.to_square
        if target - move.from_square != step or not chess.BB_KNIGHT_ATTACKS[king] & chess.BB_SQUARES[target]:
            continue
        support = chess.BB_PAWN_ATTACKS[color][target] & pawns & CENTER
        child = context.child(move)
        if not support:
            continue
        for take in child.generate_legal_captures(from_mask=opposing_knights, to_mask=chess.BB_SQUARES[target]):
            bishops = child.pieces_mask(chess.BISHOP, color)
            for reply in play(child, take).generate_legal_captures(from_mask=bishops, to_mask=chess.BB_SQUARES[target]):
                yield Explanation(
                    move, "pawn_covers_knight_entry_and_supports_center",
                    ("The pawn supports the center and takes away a clean knight entry with check.",),
                    bindings=(("central_pawn", chess.lsb(support)), ("entry_square", target)),
                    lines=((move, take, reply),),
                )


@rule()
def pawn_defends_knight_and_opens_bishop_diagonal(context):
    board = context.board
    color = board.turn
    knights = board.pieces_mask(chess.KNIGHT, color) & CENTER
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    if not knights or not bishops or not enemy_bishops:
        return
    pawns = board.pieces_mask(chess.PAWN, color)
    forward = 8 if color else -8
    home = chess.BB_RANK_2 if color else chess.BB_RANK_7
    for move in board.generate_legal_moves(from_mask=pawns & home):
        source, landing = move.from_square, move.to_square
        covered = chess.BB_PAWN_ATTACKS[color][landing] & knights
        behind = board.attackers_mask(color, source) & bishops
        if landing - source != forward or not covered or not behind:
            continue
        child = context.child(move)
        for threat in child.generate_legal_captures(from_mask=enemy_bishops, to_mask=covered):
            recapture = chess.Move(landing, threat.to_square)
            if not play(child, threat).is_legal(recapture):
                continue
            for bishop in chess.scan_forward(behind):
                added = child.attacks(bishop) - board.attacks(bishop)
                if added & chess.ray(bishop, source):
                    yield Explanation(
                        move, "pawn_defends_knight_and_opens_bishop_diagonal",
                        ("The pawn can recapture if an opposing bishop takes the central knight.",
                         "The advance also opens a friendly bishop diagonal."),
                        bindings=(("pawn", landing), ("knight", threat.to_square), ("bishop", bishop)),
                        lines=((move, threat, recapture),),
                    )
