"""Rook exchanges."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by
from ..registry import rule


@rule()
def rook_captures_bishop_under_bishop_cover(context):
    board = context.board
    color = board.turn
    advanced_rank = chess.BB_RANK_7 if color else chess.BB_RANK_2
    rooks = board.pieces_mask(chess.ROOK, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    targets = board.pieces_mask(chess.BISHOP, not color) & advanced_rank
    for move in board.generate_legal_captures(from_mask=rooks, to_mask=targets):
        square = chess.BB_SQUARES[move.to_square]
        child = context.child(move)
        support = child.attackers_mask(color, move.to_square) & bishops
        if support and not any(child.generate_legal_captures(to_mask=square)):
            yield Explanation(
                move, "rook_captures_bishop_under_bishop_cover",
                ("The rook takes on the opposing second rank while the bishop remains in support.",),
                bindings=(("supporting_bishop", chess.lsb(support)),),
                lines=((move,),),
            )


@rule(moves=moves_by(chess.ROOK, target=chess.QUEEN))
def rook_trades_for_queen(context, moves):
    for move in moves:
        replies = context.captures_on_landing(move)
        if replies:
            yield Explanation(
                move, "rook_trades_for_queen",
                ("The rook takes a queen even when the opponent can take the rook back.",),
                bindings=(("queen_square", move.to_square),),
                lines=tuple((move, reply) for reply in replies),
            )


@rule()
def rook_exchanges_on_open_central_file(context):
    board = context.board
    color = board.turn
    central_files = chess.BB_FILE_D | chess.BB_FILE_E
    own_rooks = board.pieces_mask(chess.ROOK, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    if board.queens or own_rooks.bit_count() != enemy_rooks.bit_count():
        return
    for move in board.generate_legal_captures(from_mask=own_rooks & central_files, to_mask=enemy_rooks & central_files):
        file = chess.BB_FILES[chess.square_file(move.from_square)]
        if not file & chess.BB_SQUARES[move.to_square] or file & board.pawns:
            continue
        square = chess.BB_SQUARES[move.to_square]
        for reply in context.child(move).generate_legal_captures(from_mask=enemy_bishops, to_mask=square):
            yield Explanation(
                move, "rook_exchanges_on_open_central_file",
                ("The rook takes the opposing rook on the open file and an opposing bishop can recapture.",),
                bindings=(("exchange_square", move.to_square), ("bishop", reply.from_square)),
                lines=((move, reply),),
            )


@rule(moves=moves_by(chess.ROOK, target=chess.KNIGHT))
def rook_capture_unmasks_attack_on_knight(context, moves):
    board = context.board
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color)
    knights = board.pieces_mask(chess.KNIGHT, not color)
    if rooks.bit_count() < 2 or knights.bit_count() < 2:
        return
    for move in moves:
        source, target = move.from_square, move.to_square
        file = chess.BB_FILES[chess.square_file(source)]
        if chess.BB_SQUARES[target] & file:
            continue
        child = context.child(move)
        if context.captures_on_landing(move):
            continue
        for rook in chess.scan_forward(rooks & file & ~chess.BB_SQUARES[source]):
            threats = (child.attacks_mask(rook) & ~board.attacks_mask(rook)) & knights & file
            if threats:
                yield Explanation(
                    move, "rook_capture_unmasks_attack_on_knight",
                    ("The front rook wins one knight and clears the file for the rear rook to attack the other.",),
                    bindings=(("captured_knight", target), ("rear_rook", rook),
                              ("attacked_knight", chess.lsb(threats))),
                    lines=((move,),),
                )


@rule()
def rook_guards_pawn_and_attacks_its_opponent(context):
    board = context.board
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    edge = chess.BB_FILE_A | chess.BB_FILE_H
    if not all((rooks, enemy_rooks, pawns & edge, enemy_pawns & edge)):
        return
    for move in board.generate_legal_moves(from_mask=rooks, to_mask=edge):
        if board.is_capture(move):
            continue
        square = move.to_square
        child = context.child(move)
        line = child.attacks_mask(square) & chess.BB_FILES[chess.square_file(square)]
        if not (line & pawns and line & enemy_pawns):
            continue
        if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[square])):
            continue
        for take in child.generate_legal_captures(from_mask=enemy_rooks, to_mask=line & pawns):
            reply = chess.Move(square, take.to_square)
            if reply in play(child, take).legal_moves:
                yield Explanation(
                    move, "rook_guards_pawn_and_attacks_its_opponent",
                    ("The rook guards its pawn against the opposing rook and attacks the enemy pawn on the same file.",),
                    bindings=(("rook", square), ("guarded_pawn", take.to_square),
                              ("attacked_pawn", chess.lsb(line & enemy_pawns))),
                    lines=((move, take, reply),),
                )


@rule()
def rook_trades_with_invader_on_edge_file(context):
    board = context.board
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    edge = chess.BB_FILE_A | chess.BB_FILE_H
    home_rank = chess.BB_RANK_1 if color else chess.BB_RANK_8
    for move in board.generate_legal_captures(from_mask=rooks & edge & home_rank, to_mask=enemy_rooks & edge):
        if chess.square_file(move.from_square) != chess.square_file(move.to_square):
            continue
        child = context.child(move)
        for reply in child.generate_legal_captures(
                from_mask=enemy_bishops, to_mask=chess.BB_SQUARES[move.to_square]):
            yield Explanation(
                move, "rook_trades_with_invader_on_edge_file",
                ("The rook trades off the opposing rook that has invaded its file.",),
                bindings=(("invading_rook", move.to_square), ("opposing_bishop", reply.from_square)),
                lines=((move, reply),),
            )


@rule(moves=moves_by(chess.ROOK, target=chess.PAWN))
def recapture_before_rook_invasion(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        pawns = board.attackers_mask(us, end) & board.pawns
        if not pawns:
            continue
        child = context.child(move)
        if exchange_on(child, end)[0]:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.ROOK:
                continue
            file = chess.BB_FILES[chess.square_file(end)]
            between = chess.between(take.from_square, end) & file
            if not between:
                continue
            taken = play(child, take)
            for back in taken.generate_legal_captures(from_mask=pawns, to_mask=chess.BB_SQUARES[end]):
                if not board.is_legal(back):
                    continue
                other = context.child(back)
                for enter in other.generate_legal_moves(from_mask=chess.BB_SQUARES[take.from_square],
                                                        to_mask=between):
                    post = enter.to_square
                    if not other.attackers_mask(not us, post) & board.knights:
                        continue
                    attack = play(other, enter)
                    targets = attack.attacks_mask(post) & (board.bishops | board.knights) & board.occupied_co[us]
                    if targets and not attack.is_attacked_by(us, post):
                        yield Explanation(move, "trade_rooks_before_knight_supported_invasion",
                                          ("The rook can recapture first and meet a rook exchange with the pawn."
                                           " Taking with the pawn first allows a protected rook entry"
                                           " against a minor piece.",),
                                          bindings=(("target", chess.lsb(targets)),),
                                          lines=((move, take, back), (back, enter)))
