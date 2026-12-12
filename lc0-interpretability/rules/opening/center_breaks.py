"""Center breaks."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, double_pawn_advances, moves_by, queen_targets_pawn_in_front_of_corner_rook
from ..registry import rule


@rule(when=double_pawn_advances)
def flank_pawn_joins_center_outpost(context):
    board = context.board
    color = board.turn
    own_pawns = board.pieces_mask(chess.PAWN, color) & CENTER
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_pawns = board.pieces(chess.PAWN, not color)
    enemy_near_center = (chess.BB_RANK_5 if color else chess.BB_RANK_4) & CENTER
    for pawn in enemy_pawns & enemy_near_center:
        for base in board.attackers(not color, pawn) & enemy_pawns:
            pressure = board.attackers_mask(color, base) & knights
            for square, move in context.query(double_pawn_advances).items():
                desired = chess.BB_PAWN_ATTACKS[color][square] & enemy_near_center
                desired &= ~board.occupied | knights
                if not any(board.attackers_mask(color, outpost) & own_pawns
                           for outpost in chess.scan_forward(desired)):
                    continue
                if pressure or desired & knights:
                    yield Explanation(
                        move, "flank_pawn_joins_center_outpost",
                        ("The flank pawn joins a central pawn in controlling an outpost beside the opposing pawn chain.",),
                        bindings=(("outpost", chess.lsb(desired)), ("opposing_pawn", pawn)),
                        lines=((move,),),
                    )


@rule(when=double_pawn_advances)
def flank_pawn_contests_center(context):
    board = context.board
    color = board.turn
    forward = 8 if color else -8
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    if not enemy_knights:
        return
    advances = context.query(double_pawn_advances)
    for landing, move in advances.items():
        if chess.BB_SQUARES[landing] & CENTER:
            continue
        contested = chess.BB_PAWN_ATTACKS[color][landing] & CENTER
        for square in chess.scan_forward(contested):
            opponent_start = square + 2 * forward
            intermediate = square + forward
            if (board.piece_at(opponent_start) != chess.Piece(chess.PAWN, not color)
                    or board.occupied & (chess.BB_SQUARES[intermediate] | chess.BB_SQUARES[square])):
                continue
            file_offset = chess.square_file(square) - chess.square_file(landing)
            center_landing = square - forward + file_offset
            if center_landing not in advances:
                continue
            center_move = advances[center_landing]
            child = context.child(center_move)
            for capture in child.generate_legal_captures(
                from_mask=enemy_knights, to_mask=chess.BB_SQUARES[center_landing]
            ):
                if any(play(child, capture).generate_legal_captures(to_mask=chess.BB_SQUARES[center_landing])):
                    continue
                yield Explanation(
                    move, "flank_pawn_contests_center",
                    ("The flank pawn attacks the vacant central square an opposing pawn can reach in two steps.",
                     "An opposing knight can take the adjacent central pawn after its advance without an immediate recapture."),
                    bindings=(("flank_landing", landing), ("contested_square", square),
                              ("enemy_pawn", opponent_start), ("central_landing", center_landing),
                              ("enemy_knight", capture.from_square)),
                    lines=((center_move, capture),),
                )


@rule(when=double_pawn_advances)
def flank_pawn_challenges_occupied_center(context):
    board = context.board
    color = board.turn
    targets = board.occupied_co[not color] & CENTER
    if not targets:
        return
    friendly_pawns = board.pieces_mask(chess.PAWN, color)
    friendly_nonpawns = board.occupied_co[color] & ~friendly_pawns
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    enemy_flank_pawns = enemy_pawns & ~CENTER
    queens = board.pieces(chess.QUEEN, not color)
    shelter_is_targeted = any(next(queen_targets_pawn_in_front_of_corner_rook(board, queen, not color), None)
                              is not None for queen in queens)
    friendly_knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    queen_and_bishop_target_knight = any(board.attackers_mask(not color, knight) & enemy_bishops
                                         for queen in queens for knight in board.attacks(queen) & friendly_knights)
    advances = context.query(double_pawn_advances)
    forward = 8 if color else -8
    central_advances = {
        move.to_square for move in board.generate_legal_moves(from_mask=friendly_pawns, to_mask=CENTER)
        if move.to_square - move.from_square in (forward, 2 * forward)
    }
    for landing, move in advances.items():
        if chess.BB_SQUARES[landing] & CENTER:
            continue
        contested = chess.BB_PAWN_ATTACKS[color][landing] & targets
        if not contested:
            continue
        child = context.child(move)
        if (any(child.generate_legal_captures(from_mask=enemy_flank_pawns,
                                              to_mask=chess.BB_SQUARES[landing]))
                or any(child.generate_legal_ep(from_mask=enemy_flank_pawns))):
            continue
        for square in chess.scan_forward(contested):
            own_center_square = square - forward
            same_rank = chess.BB_RANKS[chess.square_rank(square)]
            center_pawns = friendly_pawns & CENTER & same_rank
            if (own_center_square in advances and center_pawns
                    and chess.BB_SQUARES[square] & enemy_knights):
                yield Explanation(
                    move, "flank_pawn_chases_knight_beside_advanced_pawn",
                    ("The advancing flank pawn attacks a central knight beside a friendly advanced pawn.",),
                    bindings=(("flank_pawn", landing), ("knight", square),
                              ("central_pawn", chess.lsb(center_pawns))),
                    lines=((move,),),
                )
            if (own_center_square in central_advances
                    or chess.BB_SQUARES[own_center_square] & friendly_nonpawns):
                continue
            yield Explanation(
                move, "flank_pawn_challenges_occupied_center",
                ("The flank pawn attacks an opposing piece on a central square.",
                 "A pawn cannot advance into the center on that file.",
                 "An opposing pawn outside the center cannot immediately capture the advancing pawn."),
                bindings=(("flank_landing", landing), ("contested_square", square)),
            )
            doubled = enemy_pawns & chess.BB_FILES[chess.square_file(landing)]
            if (doubled.bit_count() >= 2 and enemy_pawns & chess.BB_SQUARES[square]
                    and not (shelter_is_targeted or queen_and_bishop_target_knight)):
                yield Explanation(
                    move, "flank_pawn_break_on_doubled_pawn_file",
                    ("The flank pawn advances on a file with doubled enemy pawns and attacks a central pawn.",),
                    bindings=(("flank_landing", landing), ("contested_square", square)),
                    lines=((move,),),
                )


@rule(moves=moves_by(chess.PAWN, to_mask=CENTER))
def supported_pawn_break_against_locked_center(context, moves):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    queens = board.pieces_mask(chess.QUEEN, color)
    if not knights or not queens:
        return
    forward = 8 if color else -8
    for move in moves:
        landing = move.to_square
        if landing - move.from_square != forward:
            continue
        contested = chess.BB_PAWN_ATTACKS[color][landing] & CENTER & enemy_pawns
        if not contested:
            continue
        child = context.child(move)
        support = child.attackers(color, landing)
        if not support & knights:
            continue
        for queen in support & queens:
            if (chess.square_file(queen) == chess.square_file(landing)
                    or chess.square_rank(queen) == chess.square_rank(landing)):
                continue
            for square in chess.scan_forward(contested):
                if chess.BB_SQUARES[square - forward] & pawns:
                    yield Explanation(
                        move, "supported_pawn_break_against_locked_center",
                        ("The pawn attacks the opposing pawn in a pair of locked central pawns.",
                         "A knight and a queen on a diagonal both support the advance."),
                        bindings=(("landing", landing), ("contested_pawn", square),
                                  ("queen", queen), ("knight", next(iter(support & knights)))),
                        lines=((move,),),
                    )


@rule(moves=moves_by(chess.PAWN, to_mask=CENTER))
def pawn_break_supported_by_bishop_and_queen(context, moves):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color) & CENTER
    queen = board.pieces_mask(chess.QUEEN, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    forward = 8 if color else -8
    blocked_pawns = pawns << 8 if color else pawns >> 8
    if not enemy_pawns or not queen or not bishops:
        return
    for move in moves:
        landing = move.to_square
        if landing - move.from_square != forward:
            continue
        contested = chess.BB_PAWN_ATTACKS[color][landing] & enemy_pawns & ~blocked_pawns
        if not contested:
            continue
        child = context.child(move)
        support = child.attackers(color, landing)
        queen_support = support & queen & chess.BB_FILES[chess.square_file(landing)]
        if queen_support and support & bishops:
            yield Explanation(
                move, "pawn_break_supported_by_bishop_and_queen",
                ("The pawn attacks an opposing central pawn that has no friendly pawn directly in front of it.",
                 "A bishop and a queen along the file both support the advance."),
                bindings=(("landing", landing), ("contested_pawn", chess.lsb(contested)),
                          ("queen", min(queen_support)), ("bishop", min(support & bishops))),
                lines=((move,),),
            )
