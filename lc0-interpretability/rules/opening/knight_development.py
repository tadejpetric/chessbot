"""Knight development."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, double_pawn_advances
from ..registry import rule


@rule()
def knight_develops_against_pawn_under_bishop_pressure(context):
    board = context.board
    color = board.turn
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    development_rank = chess.BB_RANK_3 if color else chess.BB_RANK_6
    knights = board.pieces_mask(chess.KNIGHT, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color) & CENTER
    if not bishops or not enemy_knights or not enemy_pawns:
        return
    if any(board.attackers_mask(not color, knight) & enemy_bishops
           for knight in chess.scan_forward(knights & CENTER)):
        return
    for move in board.generate_legal_moves(from_mask=knights & home, to_mask=development_rank):
        if board.is_capture(move):
            continue
        contested = chess.BB_KNIGHT_ATTACKS[move.to_square] & enemy_pawns
        if not contested:
            continue
        child = context.child(move)
        if context.captures_on_landing(move):
            continue
        for pawn in chess.scan_forward(contested):
            defenders = chess.BB_KNIGHT_ATTACKS[pawn] & enemy_knights
            for defender in chess.scan_forward(defenders):
                if child.attackers_mask(color, defender) & bishops:
                    yield Explanation(
                        move, "knight_develops_against_pawn_under_bishop_pressure",
                        ("The knight develops and attacks a central pawn.",
                         "A friendly bishop already attacks a knight that guards that pawn."),
                        bindings=(("knight", move.to_square), ("pawn", pawn), ("defender", defender)),
                        lines=((move,),),
                    )


@rule()
def knight_develops_to_contest_center_pawns(context):
    board = context.board
    color = board.turn
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    pawns = board.pieces_mask(chess.PAWN, color) & CENTER
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    knights = board.pieces_mask(chess.KNIGHT, color) & home
    if pawns.bit_count() < 2 or not (enemy_pawns & CENTER):
        return
    for move in board.generate_legal_moves(from_mask=knights):
        if board.is_capture(move):
            continue
        attacks = chess.BB_KNIGHT_ATTACKS[move.to_square]
        covered = attacks & pawns
        child = context.child(move)
        for pawn in chess.scan_forward(covered):
            attackers = board.attackers_mask(not color, pawn) & enemy_pawns & CENTER & attacks
            for take in child.generate_legal_captures(from_mask=attackers, to_mask=chess.BB_SQUARES[pawn]):
                reply = chess.Move(move.to_square, pawn)
                if reply in play(child, take).legal_moves:
                    yield Explanation(
                        move, "knight_develops_to_contest_center_pawns",
                        ("The knight attacks a central pawn and can recapture if that pawn takes in the center.",),
                        bindings=(("knight", move.to_square), ("protected_pawn", pawn), ("opposing_pawn", take.from_square)),
                        lines=((move, take, reply),),
                    )


@rule()
def knight_clears_castling_while_avoiding_advanced_pawn(context):
    board = context.board
    color = board.turn
    if not board.has_kingside_castling_rights(color) or board.is_check():
        return
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    kingside_knight = board.pieces_mask(chess.KNIGHT, color) & home & chess.BB_FILE_G
    natural_square = chess.F3 if color else chess.F6
    pawns = board.pieces_mask(chess.PAWN, not color)
    if not board.attackers_mask(not color, natural_square) & pawns & CENTER:
        return
    for move in board.generate_legal_moves(from_mask=kingside_knight):
        if board.is_capture(move):
            continue
        child = context.child(move)
        if child.is_check() or context.captures_on_landing(move):
            continue
        continuation = child.copy(stack=False)
        continuation.turn = color
        if any(continuation.is_kingside_castling(castle) for castle in continuation.generate_castling_moves()):
            yield Explanation(
                move, "knight_clears_castling_while_avoiding_advanced_pawn",
                ("The knight clears the way to castle and avoids the opposing central pawn's attack.",),
                bindings=(("knight", move.to_square), ("attacked_square", natural_square)),
                lines=((move,),),
            )


@rule()
def kingside_knight_develops_and_covers_center(context):
    board = context.board
    color = board.turn
    if not board.has_kingside_castling_rights(color):
        return
    home = chess.G1 if color else chess.G8
    destination = chess.F3 if color else chess.F6
    if board.piece_at(home) != chess.Piece(chess.KNIGHT, color):
        return
    move = chess.Move(home, destination)
    if move not in context.legal_moves or board.is_capture(move):
        return
    guarded = chess.BB_KNIGHT_ATTACKS[destination] & board.pieces_mask(chess.PAWN, color) & CENTER
    child = context.child(move)
    if guarded and not any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[destination])):
        yield Explanation(
            move, "kingside_knight_develops_and_covers_center",
            ("The knight develops toward the center, guards a pawn and clears a square for castling.",),
            bindings=(("knight", destination), ("guarded_pawn", chess.lsb(guarded))),
            lines=((move,),),
        )


@rule(when=double_pawn_advances)
def knight_develops_to_back_contested_pawn_advance(context):
    board = context.board
    color = board.turn
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    pawns = board.pieces_mask(chess.PAWN, color)
    if not pawns & CENTER:
        return
    enemy_pawns = board.pieces_mask(chess.PAWN, not color) & ~CENTER
    for square, advance in context.query(double_pawn_advances).items():
        target = chess.BB_SQUARES[square]
        if not target & CENTER:
            continue
        contested = board.attackers_mask(not color, square) & enemy_pawns
        if not contested:
            continue
        knights = board.pieces_mask(chess.KNIGHT, color) & home
        natural_squares = (chess.BB_C3 | chess.BB_F3) if color else (chess.BB_C6 | chess.BB_F6)
        for move in board.generate_legal_moves(from_mask=knights, to_mask=natural_squares):
            if board.is_capture(move) or not chess.BB_KNIGHT_ATTACKS[move.to_square] & target:
                continue
            ready = context.child(move)
            if ready.is_check() or any(ready.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
                continue
            turn = play(ready, chess.Move.null())
            if not turn.is_legal(advance):
                continue
            after = play(turn, advance)
            recapture = chess.Move(move.to_square, advance.to_square)
            for take in after.generate_legal_captures(from_mask=contested, to_mask=target):
                if play(after, take).is_legal(recapture):
                    yield Explanation(
                        move, "knight_develops_to_back_contested_pawn_advance",
                        ("The knight develops and can retake if the opposing flank pawn captures after the central advance.",),
                        bindings=(("break_square", advance.to_square), ("attacking_pawn", take.from_square)),
                        lines=((move,),),
                    )


@rule()
def kingside_knight_develops_against_opposing_center_pawn(context):
    board = context.board
    color = board.turn
    if not board.has_kingside_castling_rights(color):
        return
    origin = chess.G1 if color else chess.G8
    land = chess.F3 if color else chess.F6
    if board.piece_at(origin) != chess.Piece(chess.KNIGHT, color):
        return
    move = chess.Move(origin, land)
    own_pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    attacks = chess.BB_KNIGHT_ATTACKS[land] & CENTER & enemy_pawns
    # Keep this preference for a fixed center, where the target pawn cannot simply advance.
    step = 8 if color else -8
    locked = attacks & (own_pawns << step if color else own_pawns >> -step)
    if not locked or not board.is_legal(move) or board.is_capture(move):
        return
    child = context.child(move)
    own_queens = board.pieces_mask(chess.QUEEN, color)
    square = chess.BB_SQUARES[land]
    lines = []
    for take in child.generate_legal_captures(to_mask=square):
        if child.piece_type_at(take.from_square) != chess.KNIGHT:
            return
        reply = next(play(child, take).generate_legal_captures(from_mask=own_queens, to_mask=square), None)
        if reply is None:
            return
        lines.append((move, take, reply))
    yield Explanation(
        move, "kingside_knight_develops_against_opposing_center_pawn",
        ("Developing the knight clears the way to castle and attacks a locked central pawn.",),
        bindings=(("knight", land), ("opposing_pawn", chess.lsb(locked))),
        lines=tuple(lines) or ((move,),),
    )


@rule()
def developing_knight_guards_attacked_knight(context):
    board = context.board
    color = board.turn
    knights = board.pieces_mask(chess.KNIGHT, color)
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    second = chess.BB_RANK_2 if color else chess.BB_RANK_7
    third = chess.BB_RANK_3 if color else chess.BB_RANK_6
    blocking_pawns = board.pieces_mask(chess.PAWN, color) & third & ~(chess.BB_FILE_A | chess.BB_FILE_H)
    if not blocking_pawns:
        return
    for move in board.generate_legal_moves(from_mask=knights & home, to_mask=second):
        if board.is_capture(move) or not chess.BB_KNIGHT_ATTACKS[move.from_square] & blocking_pawns:
            continue
        defended_knights = chess.BB_KNIGHT_ATTACKS[move.to_square] & knights
        for knight in chess.scan_forward(defended_knights):
            if board.attackers_mask(not color, knight) & (board.bishops | board.knights):
                yield Explanation(
                    move, "developing_knight_guards_attacked_knight",
                    ("A friendly pawn occupies the knight's deeper development square.",
                     "Developing behind the pawn line guards another knight under minor-piece attack."),
                    bindings=(("knight", move.to_square), ("defended_knight", knight)),
                    lines=((move,),),
                )


@rule()
def knight_develops_without_screening_queen_bishop(context):
    board = context.board
    color = board.turn
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    knights = board.pieces_mask(chess.KNIGHT, color) & home
    queens = board.pieces(chess.QUEEN, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    enemy_queens = board.pieces_mask(chess.QUEEN, not color)
    pawns = board.pieces_mask(chess.PAWN, color)
    if not all((knights, queens, bishops)):
        return
    for queen in queens:
        for bishop in board.attacks(queen) & bishops:
            pressures_knight = board.attacks_mask(bishop) & board.attacks_mask(queen) & enemy_knights
            queen_attacks_bishop = board.attackers_mask(not color, bishop) & enemy_queens
            if not (pressures_knight or queen_attacks_bishop):
                continue
            screen = chess.between(queen, bishop)
            if not any(board.generate_legal_moves(from_mask=knights, to_mask=screen)):
                continue
            for move in board.generate_legal_moves(from_mask=knights, to_mask=~screen & chess.BB_ALL):
                covered = chess.BB_KNIGHT_ATTACKS[move.to_square] & pawns
                if board.is_capture(move) or not (covered & CENTER and covered & ~CENTER):
                    continue
                if not context.captures_on_landing(move):
                    yield Explanation(
                        move, "knight_develops_without_screening_queen_bishop",
                        ("The knight covers two pawns and keeps the queen's line to the bishop clear.",
                         "The line supports the bishop in the current confrontation."),
                        bindings=(("knight", move.to_square), ("queen", queen), ("bishop", bishop)),
                        lines=((move,),),
                    )
