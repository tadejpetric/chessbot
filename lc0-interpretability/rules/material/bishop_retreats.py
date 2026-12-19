"""Bishop retreats."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import knight_bishop_retreat_lines, moves_by
from ..registry import rule


@rule()
def knight_covers_bishop_retreat(context):
    for move, retreat, take, recapture in knight_bishop_retreat_lines(context):
        yield Explanation(
            move, "knight_covers_bishop_retreat",
            ("The knight attacks a bishop and covers one of its legal retreats.",
             "The knight can take the bishop there and draw an edge pawn onto an inner file."),
            bindings=(("knight", move.to_square), ("bishop", retreat.from_square),
                      ("retreat", retreat.to_square), ("edge_pawn", recapture.from_square)),
            lines=((move, retreat, take, recapture),),
        )


@rule(moves=moves_by(chess.BISHOP, target=chess.BISHOP))
def bishop_retreat_preserves_pawn_recaptures(context, moves):
    board = context.board
    color = board.turn
    enemy_queen = board.pieces_mask(chess.QUEEN, not color)
    pawns = board.pieces_mask(chess.PAWN, color)
    for exchange in moves:
        source = exchange.from_square
        if not board.attackers_mask(color, source) & pawns:
            continue
        queen_recapture = next(context.child(exchange).generate_legal_captures(
            from_mask=enemy_queen, to_mask=chess.BB_SQUARES[exchange.to_square]
        ), None)
        if queen_recapture is None:
            continue

        for retreat in board.generate_legal_moves(from_mask=chess.BB_SQUARES[source]):
            if board.is_capture(retreat):
                continue
            child = context.child(retreat)
            take = chess.Move(exchange.to_square, retreat.to_square)
            if not child.is_legal(take):
                continue
            recaptures = tuple(play(child, take).generate_legal_captures(
                from_mask=pawns, to_mask=chess.BB_SQUARES[retreat.to_square]
            ))
            if len(recaptures) < 2:
                continue
            yield Explanation(
                retreat, "bishop_retreat_preserves_pawn_recaptures",
                ("The bishop can retreat and still allow an exchange backed by either of two pawns.",
                 "Taking the opposing bishop immediately would let the opposing queen recapture."),
                bindings=(("bishop", source), ("retreat", retreat.to_square),
                          ("opposing_bishop", exchange.to_square), ("queen", queen_recapture.from_square)),
                lines=tuple((retreat, take, reply) for reply in recaptures)
                       + ((exchange, queen_recapture),),
            )


@rule(moves=moves_by(chess.BISHOP))
def bishop_retreat_guards_knight_against_bishop(context, moves):
    board = context.board
    color = board.turn
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    if not knights or not enemy_bishops or not enemy_knights:
        return
    for move in moves:
        if board.is_capture(move) or not chess.BB_KNIGHT_ATTACKS[move.from_square] & enemy_knights:
            continue
        child = context.child(move)
        for knight in child.attacks(move.to_square) & knights:
            for attacker in child.attackers(not color, knight) & enemy_bishops:
                screen = chess.between(attacker, move.to_square) & child.occupied
                if screen == chess.BB_SQUARES[knight]:
                    yield Explanation(
                        move, "bishop_retreat_guards_knight_against_bishop",
                        ("The bishop evades a knight attack and backs its own knight against an opposing bishop.",),
                        bindings=(("bishop", move.to_square), ("knight", knight), ("attacker", attacker)),
                        lines=((move,),),
                    )


@rule(moves=moves_by(chess.BISHOP))
def bishop_retreat_attacks_pawn_that_chased_it(context, moves):
    board = context.board
    color = board.turn
    enemy_pawns = board.pieces_mask(chess.PAWN, not color) & (chess.BB_FILE_A | chess.BB_FILE_H)
    if not enemy_pawns:
        return
    for move in moves:
        attackers = board.attackers_mask(not color, move.from_square) & enemy_pawns
        if not attackers or board.is_capture(move):
            continue
        child = context.child(move)
        counterattack = child.attacks_mask(move.to_square) & attackers
        if not counterattack or context.captures_on_landing(move):
            continue
        yield Explanation(
            move, "bishop_retreat_attacks_pawn_that_chased_it",
            ("The bishop evades an edge pawn's attack and attacks that pawn from a new square.",
             "The opponent has no immediate legal capture on the retreat square."),
            bindings=(("bishop", move.to_square), ("pawn", chess.lsb(counterattack))),
            lines=((move,),),
        )


def queen_can_trade_on_pawn(board, queen):
    """Can the chased queen take a queen-guarded pawn with a rook behind it?"""
    us = board.turn
    file = chess.BB_FILES[chess.square_file(queen)]
    if not board.attackers_mask(us, queen) & board.rooks & file:
        return False
    for take in board.generate_legal_captures(from_mask=chess.BB_SQUARES[queen], to_mask=board.pawns & file):
        end = take.to_square
        if board.attackers_mask(not us, end) & board.queens and not exchange_on(play(board, take), end)[0]:
            return True
    return False


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_attacks_queen_with_inner_pawn_support(context, moves):
    board = context.board
    color = board.turn
    queens = board.pieces_mask(chess.QUEEN, not color)
    pawns = board.pieces_mask(chess.PAWN, color) & ~(chess.BB_FILE_A | chess.BB_FILE_H)
    if not queens or not pawns:
        return
    for move in moves:
        child = context.child(move)
        landing = move.to_square
        for take in child.generate_legal_captures(from_mask=queens, to_mask=chess.BB_SQUARES[landing]):
            if take.from_square not in child.attacks(landing) or queen_can_trade_on_pawn(child, take.from_square):
                continue
            recapture = next(play(child, take).generate_legal_captures(
                from_mask=pawns, to_mask=chess.BB_SQUARES[landing]
            ), None)
            if recapture:
                yield Explanation(
                    move, "bishop_attacks_queen_with_inner_pawn_support",
                    ("The bishop attacks the queen from a square where an interior pawn can recapture.",),
                    bindings=(("bishop", landing), ("queen", take.from_square), ("pawn", recapture.from_square)),
                    lines=((move, take, recapture),),
                )


@rule(moves=moves_by(chess.BISHOP))
def bishop_retreats_under_queen_cover_to_guard_center(context, moves):
    board = context.board
    color = board.turn
    near = (chess.BB_D4 | chess.BB_E4) if color else (chess.BB_D5 | chess.BB_E5)
    far = (chess.BB_D5 | chess.BB_E5) if color else (chess.BB_D4 | chess.BB_E4)
    pawns = board.pieces_mask(chess.PAWN, color) & (near | far)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    queens = board.pieces_mask(chess.QUEEN, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    if not all((pawns, enemy_pawns, queens, bishops)):
        return
    attacked = chess.SquareSet(pawn for pawn in chess.scan_forward(pawns)
                               if board.attackers_mask(not color, pawn) & enemy_pawns)
    if not attacked:
        return
    for move in moves:
        source, target = move.from_square, move.to_square
        if (target > source) == color or board.is_capture(move):
            continue
        attacking = board.attackers_mask(not color, source) & enemy_pawns
        if not attacking:
            continue
        child = context.child(move)
        if not child.attackers_mask(color, target) & queens:
            continue
        if context.captures_on_landing(move):
            continue
        guarded = child.attacks(target) & attacked
        advanced_under_same_attack = any(attacked & far & chess.BB_PAWN_ATTACKS[not color][pawn]
                                         for pawn in chess.scan_forward(attacking))
        near_rule = "bishop_retreat_covers_home_center_pawn"
        if advanced_under_same_attack and not guarded & far:
            near_rule = "bishop_retreat_covers_home_center_pawn_leaving_advanced_pawn_under_pressure"
        for zone, rule in (
            (far, "bishop_retreat_covers_advanced_center_pawn"),
            (near, near_rule),
        ):
            for pawn in guarded & zone:
                yield Explanation(
                    move, rule,
                    ("The bishop retreats out of pawn attack under queen cover and guards an attacked central pawn.",),
                    bindings=(("bishop", target), ("guarded_pawn", pawn)),
                    lines=((move,),),
                )
