"""Pawn moves that claim or contest central squares."""

import chess

from .core import Context, Explanation
from .geometry import play
from .material import knight_bishop_retreat_lines


CENTER = chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5


def supported_center_pawn_advance(context):
    board = context.board
    color = board.turn
    home_rank = chess.BB_RANK_2 if color else chess.BB_RANK_7
    rear_rank = chess.BB_RANK_1 if color else chess.BB_RANK_8
    pawns = board.pieces_mask(chess.PAWN, color)
    bishops = board.pieces(chess.BISHOP, color)
    heavy_pieces = board.pieces(chess.ROOK, color) | board.pieces(chess.QUEEN, color)
    for move in board.generate_legal_moves(from_mask=pawns & home_rank, to_mask=CENTER):
        source, target = move.from_square, move.to_square
        if abs(target - source) != 16:
            continue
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


def double_pawn_advances(context):
    board = context.board
    color = board.turn
    forward = 8 if color else -8
    pawns = board.pieces_mask(chess.PAWN, color)
    advances = {}
    for move in context.legal_moves:
        if (move.to_square - move.from_square == 2 * forward
                and chess.BB_SQUARES[move.from_square] & pawns):
            advances[move.to_square] = move
    return advances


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


def flank_pawn_challenges_occupied_center(context):
    board = context.board
    color = board.turn
    targets = board.occupied_co[not color] & CENTER
    if not targets:
        return
    enemy_flank_pawns = board.pieces_mask(chess.PAWN, not color) & ~CENTER
    advances = context.query(double_pawn_advances)
    forward = 8 if color else -8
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
            if square - forward in advances:
                continue
            yield Explanation(
                move, "flank_pawn_challenges_occupied_center",
                ("The flank pawn attacks an opposing piece on a central square.",
                 "A two-square advance by a pawn on that central file is unavailable.",
                 "An opposing pawn outside the center cannot immediately capture the advancing pawn."),
                bindings=(("flank_landing", landing), ("contested_square", square)),
            )


def pawn_reinforces_attacked_center(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    central_pawns = pawns & CENTER
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    if not central_pawns or not enemy_pawns:
        return
    forward = 8 if color else -8
    reinforcements = []
    for move in board.generate_legal_moves(from_mask=pawns):
        if move.to_square - move.from_square != forward:
            continue
        attacked = chess.BB_PAWN_ATTACKS[color][move.to_square] & central_pawns
        if not attacked:
            continue
        child = context.child(move)
        for capture in child.generate_legal_captures(from_mask=enemy_pawns, to_mask=attacked):
            recapture = chess.Move(move.to_square, capture.to_square)
            if not play(child, capture).is_legal(recapture):
                continue
            reinforcements.append((move, capture, recapture))
            yield Explanation(
                move, "pawn_reinforces_attacked_center",
                ("The advancing pawn can recapture if an opposing pawn takes the friendly central pawn.",),
                bindings=(("support", move.to_square), ("center", capture.to_square),
                          ("attacking_pawn", capture.from_square)),
                lines=((move, capture, recapture),),
            )

    for move, capture, _ in reinforcements:
        alternatives = {
            alternative.to_square for alternative, attack, _ in reinforcements
            if alternative != move and attack.to_square == capture.to_square
        }
        if not alternatives:
            continue
        child = context.child(move)
        for line in knight_bishop_retreat_lines(Context(child)):
            bishop = line[1].from_square
            for square in child.attacks(bishop) & alternatives:
                behind_bishop = (chess.square_rank(square) - chess.square_rank(bishop)) * forward < 0
                if behind_bishop:
                    yield Explanation(
                        move, "pawn_support_preserves_bishop_retreat",
                        ("This pawn advance supports the center and leaves a backward diagonal open for the bishop.",
                         "The other supporting pawn advance would occupy that diagonal as a knight can attack the bishop."),
                        bindings=(("bishop", bishop), ("open_retreat", square),
                                  ("support", move.to_square)),
                        lines=((move, *line),),
                    )
