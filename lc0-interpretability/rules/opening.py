"""Pawn moves that claim or contest central squares."""

import chess

from .core import Context, Explanation
from .geometry import play
from .material import bishop_pins_knight_to_king, knight_bishop_retreat_lines, queen_targets_pawn_in_front_of_corner_rook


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


def attacked_center_pawn_advances_against_knight(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color) & CENTER
    knights = board.pieces_mask(chess.KNIGHT, not color)
    forward = 8 if color else -8
    for move in board.generate_legal_moves(from_mask=pawns, to_mask=CENTER):
        source, landing = move.from_square, move.to_square
        if landing - source != forward:
            continue
        attackers = chess.BB_KNIGHT_ATTACKS[source] & knights
        counterattack = chess.BB_PAWN_ATTACKS[color][landing] & attackers
        if not counterattack:
            continue
        child = context.child(move)
        if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[landing])):
            continue
        yield Explanation(
            move, "attacked_center_pawn_advances_against_knight",
            ("The pawn steps out of the knight's attack and attacks it in turn.",
             "The opponent has no immediate legal capture of the advancing pawn."),
            bindings=(("pawn", landing), ("knight", chess.lsb(counterattack))),
            lines=((move,),),
        )


def knight_evades_pawn_to_own_center(context):
    board = context.board
    color = board.turn
    own_center = (chess.BB_D4 | chess.BB_E4) if color else (chess.BB_D5 | chess.BB_E5)
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    for move in board.generate_legal_moves(from_mask=knights, to_mask=own_center):
        source, landing = move.from_square, move.to_square
        pawn_attackers = board.attackers_mask(not color, source) & enemy_pawns
        if not pawn_attackers or board.is_capture(move):
            continue
        child = context.child(move)
        if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[landing])):
            continue
        yield Explanation(
            move, "knight_evades_pawn_to_own_center",
            ("The knight leaves the pawn's attack and reaches a central square on its own side.",
             "The opponent has no immediate legal capture on the landing square."),
            bindings=(("knight", landing), ("attacking_pawn", chess.lsb(pawn_attackers))),
            lines=((move,),),
        )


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
        if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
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


def pawn_advances_when_knight_defender_is_pinned(context):
    board = context.board
    color = board.turn
    forward = 8 if color else -8
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    if not knights or not enemy_pawns:
        return
    for move in board.generate_legal_moves(from_mask=pawns & CENTER, to_mask=CENTER):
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
        if support and not any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[target])):
            yield Explanation(
                move, "pawn_advances_when_knight_defender_is_pinned",
                ("The pawn leaves an opposing pawn's attack and advances under pawn cover.",
                 "A pin prevents the knight from recapturing on the pawn's original square."),
                bindings=(("pawn", target), ("pinned_knight", chess.lsb(defenders)), ("supporting_pawn", chess.lsb(support))),
                lines=((move,),),
            )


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
        if child.is_check() or any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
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


def pawn_and_knight_capture_on_opening_center_file(context):
    board = context.board
    color = board.turn
    enemy_pawns = board.pieces_mask(chess.PAWN, not color) & CENTER
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    own_knights = board.pieces_mask(chess.KNIGHT, color)
    pawns = board.pieces_mask(chess.PAWN, color)
    for move in board.generate_legal_captures(from_mask=pawns & ~CENTER, to_mask=enemy_pawns):
        target = chess.BB_SQUARES[move.to_square]
        if not any(board.generate_legal_captures(from_mask=own_knights, to_mask=target)):
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=enemy_knights, to_mask=target):
            for reply in play(child, take).generate_legal_captures(from_mask=own_knights, to_mask=target):
                yield Explanation(
                    move, "flank_pawn_exchanges_before_contesting_with_knight",
                    ("The pawn can trade first and the knight can recapture if the opposing knight takes.",),
                    bindings=(("center", move.to_square), ("knight", reply.from_square)),
                    lines=((move, take, reply),),
                )
    own_queens = board.pieces_mask(chess.QUEEN, color)
    for move in board.generate_legal_captures(from_mask=own_knights, to_mask=enemy_pawns):
        target = chess.BB_SQUARES[move.to_square]
        file = chess.BB_FILES[chess.square_file(move.to_square)]
        child = context.child(move)
        if not child.attackers_mask(color, move.to_square) & own_queens & file:
            continue
        for take in child.generate_legal_captures(from_mask=enemy_knights, to_mask=target):
            for reply in play(child, take).generate_legal_captures(from_mask=own_queens & file, to_mask=target):
                yield Explanation(
                    move, "knight_takes_center_pawn_with_queen_recapture",
                    ("The knight takes first and the queen can retake if the opposing knight exchanges.",),
                    bindings=(("center", move.to_square), ("queen", reply.from_square)),
                    lines=((move, take, reply),),
                )


def knight_evades_pawn_toward_checking_squares(context):
    board = context.board
    color = board.turn
    king = board.king(not color)
    if king is None:
        return
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    knights = board.pieces_mask(chess.KNIGHT, color) & CENTER
    for move in board.generate_legal_moves(from_mask=knights):
        source, landing = move.from_square, move.to_square
        if (board.is_capture(move) or not board.attackers_mask(not color, source) & enemy_pawns
                or not board.attacks_mask(source) & enemy_knights):
            continue
        entries = chess.BB_KNIGHT_ATTACKS[king] & chess.BB_KNIGHT_ATTACKS[landing] & ~board.occupied
        if entries.bit_count() >= 2 and not any(
                context.child(move).generate_legal_captures(to_mask=chess.BB_SQUARES[landing])):
            yield Explanation(
                move, "knight_evades_pawn_toward_checking_squares",
                ("The knight leaves the pawn attack for a safe square with two routes toward checks.",),
                bindings=(("knight", landing), ("opposing_king", king)),
                lines=((move,),),
            )


def pawn_covers_knight_entry_and_supports_center(context):
    board = context.board
    color = board.turn
    king = board.king(color)
    if king is None:
        return
    step = 8 if color else -8
    pawns = board.pieces_mask(chess.PAWN, color)
    opposing_knights = board.pieces_mask(chess.KNIGHT, not color)
    for move in board.generate_legal_moves(from_mask=pawns):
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


def edge_pawn_chases_supported_knight_from_entry(context):
    board = context.board
    color = board.turn
    king = board.king(color)
    if king is None:
        return
    advance = 8 if color else -8
    home = chess.BB_RANK_2 if color else chess.BB_RANK_7
    edge = chess.BB_FILE_A | chess.BB_FILE_H
    pawns = board.pieces_mask(chess.PAWN, color)
    opposing_knights = board.pieces_mask(chess.KNIGHT, not color)
    for move in board.generate_legal_moves(from_mask=pawns & home & edge):
        if move.to_square - move.from_square != advance:
            continue
        attacked = chess.BB_PAWN_ATTACKS[color][move.to_square] & opposing_knights
        for knight in chess.scan_forward(attacked):
            entry = chess.BB_KNIGHT_ATTACKS[knight] & chess.BB_KNIGHT_ATTACKS[king]
            if entry & pawns and board.attackers_mask(not color, knight) & opposing_knights:
                yield Explanation(
                    move, "edge_pawn_chases_supported_knight_from_entry",
                    ("The edge pawn drives back a supported knight that can enter with check.",),
                    bindings=(("opposing_knight", knight),),
                    lines=((move,),),
                )


def knight_evades_edge_pawn_under_pawn_cover(context):
    board = context.board
    color = board.turn
    edge = chess.BB_FILE_A | chess.BB_FILE_H
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    own_pawns = board.pieces_mask(chess.PAWN, color)
    for move in board.generate_legal_moves(from_mask=board.pieces_mask(chess.KNIGHT, color), to_mask=edge):
        if board.is_capture(move) or not board.attackers_mask(not color, move.from_square) & enemy_pawns & edge:
            continue
        child = context.child(move)
        land = move.to_square
        support = child.attackers_mask(color, land) & own_pawns
        if support and not any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[land])):
            yield Explanation(
                move, "knight_evades_edge_pawn_under_pawn_cover",
                ("The knight retreats from the edge pawn to a safe square backed by a friendly pawn.",),
                bindings=(("knight", land), ("supporting_pawn", chess.lsb(support))),
                lines=((move,),),
            )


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


def knight_takes_outpost_to_avoid_pawn_fork(context):
    board = context.board
    color = board.turn
    own_pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces(chess.PAWN, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    if knights.bit_count() < 2:
        return
    step = -8 if color else 8
    for move in board.generate_legal_moves(from_mask=knights, to_mask=CENTER):
        if board.is_capture(move) or not board.attackers_mask(color, move.to_square) & own_pawns:
            continue
        dest = chess.BB_SQUARES[move.to_square]
        child = context.child(move)
        if any(child.generate_legal_captures(to_mask=dest)):
            continue
        for pawn in enemy_pawns:
            advance = chess.Move(pawn, pawn + step)
            targets = chess.BB_PAWN_ATTACKS[not color][advance.to_square] & knights
            if (targets.bit_count() >= 2 and targets & chess.BB_SQUARES[move.from_square]
                    and not targets & dest and child.is_legal(advance) and not child.is_capture(advance)):
                yield Explanation(
                    move, "knight_takes_outpost_to_avoid_pawn_fork",
                    ("The knight takes a pawn-backed central square and steps out of a potential pawn fork.",),
                    bindings=(("knight", move.to_square), ("fork_square", advance.to_square)),
                    lines=((move, advance),),
                )


def knight_exchanges_knight_on_pawn_supported_outpost(context):
    board = context.board
    color = board.turn
    own_knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    home_rank = chess.BB_RANK_2 if color else chess.BB_RANK_7
    for move in board.generate_legal_captures(from_mask=own_knights & home_rank, to_mask=enemy_knights & CENTER):
        if not board.attackers_mask(color, move.from_square) & bishops:
            continue
        child = context.child(move)
        captures = tuple(child.generate_legal_captures(from_mask=enemy_pawns, to_mask=chess.BB_SQUARES[move.to_square]))
        retained = own_knights & CENTER & ~chess.BB_SQUARES[move.from_square]
        if captures and (len(captures) >= 2 or retained):
            yield Explanation(
                move, "knight_exchanges_knight_on_pawn_supported_outpost",
                ("A knight that blocks the bishop's diagonal can trade off the opposing pawn-supported knight.",),
                bindings=(("outpost", move.to_square),),
                lines=tuple((move, reply) for reply in captures),
            )


def knight_returns_from_edge_to_attack_outpost(context):
    board = context.board
    color = board.turn
    edge = chess.BB_FILE_A | chess.BB_FILE_H
    own_knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    central_knights = own_knights & CENTER
    if not central_knights:
        return
    for move in board.generate_legal_moves(from_mask=own_knights & edge):
        if board.is_capture(move):
            continue
        outposts = chess.BB_KNIGHT_ATTACKS[move.to_square] & CENTER & enemy_knights
        child = context.child(move)
        for outpost in chess.scan_forward(outposts):
            target = chess.BB_SQUARES[move.to_square]
            take = chess.Move(outpost, move.to_square)
            if not child.is_legal(take) or not board.attackers_mask(not color, outpost) & enemy_pawns:
                continue
            for reply in play(child, take).generate_legal_captures(
                    from_mask=board.pieces_mask(chess.QUEEN, color), to_mask=target):
                yield Explanation(
                    move, "knight_returns_from_edge_to_attack_outpost",
                    ("The knight leaves the edge and attacks the opposing knight's pawn-backed outpost.",
                     "The queen can recapture if the opposing knight takes."),
                    bindings=(("outpost", outpost),),
                    lines=((move, take, reply),),
                )


def bishop_develops_in_front_of_king_to_clear_castling(context):
    board = context.board
    color = board.turn
    if not board.has_kingside_castling_rights(color) or board.is_check():
        return
    home = 0 if color else 7
    origin = chess.square(5, home)
    destination = chess.square(4, 1 if color else 6)
    if board.piece_at(origin) != chess.Piece(chess.BISHOP, color):
        return
    move = chess.Move(origin, destination)
    if not board.is_legal(move) or board.is_capture(move):
        return
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    if any(chess.BB_SQUARES[square] & CENTER and board.attackers_mask(not color, square) & enemy_pawns
           for square in context.query(double_pawn_advances)):
        return
    child = context.child(move)
    if child.is_check() or any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[destination])):
        return
    ready = play(child, chess.Move.null())
    if any(ready.is_kingside_castling(castle) for castle in ready.generate_castling_moves()):
        yield Explanation(
            move, "bishop_develops_in_front_of_king_to_clear_castling",
            ("The bishop develops directly in front of the king and makes short castling available.",),
            bindings=(("bishop", destination),),
            lines=((move,),),
        )


def flank_pawn_escapes_bishop_and_opens_bishop_cover(context):
    board = context.board
    color = board.turn
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    edge = chess.BB_FILE_A | chess.BB_FILE_H
    own_bishops = board.pieces_mask(chess.BISHOP, color)
    for move in board.generate_legal_captures(
            from_mask=board.pieces_mask(chess.PAWN, color), to_mask=board.pieces_mask(chess.PAWN, not color) & edge):
        if not board.attackers_mask(not color, move.from_square) & enemy_bishops:
            continue
        child = context.child(move)
        land = move.to_square
        opened = child.attackers_mask(color, land) & own_bishops & ~board.attackers_mask(color, land)
        for take in child.generate_legal_captures(from_mask=enemy_rooks, to_mask=chess.BB_SQUARES[land]):
            for reply in play(child, take).generate_legal_captures(from_mask=opened, to_mask=chess.BB_SQUARES[land]):
                yield Explanation(
                    move, "flank_pawn_escapes_bishop_and_opens_bishop_cover",
                    ("The pawn leaves the opposing bishop's attack and opens a friendly bishop's diagonal.",
                     "Taking the pawn with the rook would allow a bishop recapture."),
                    bindings=(("covering_bishop", reply.from_square), ("pawn", land)),
                    lines=((move, take, reply),),
                )


def pawn_challenges_piece_in_own_center(context):
    board = context.board
    color = board.turn
    home_rank = chess.BB_RANK_2 if color else chess.BB_RANK_7
    own_center = (chess.BB_D4 | chess.BB_E4) if color else (chess.BB_D5 | chess.BB_E5)
    pawns = board.pieces_mask(chess.PAWN, color)
    targets = board.occupied_co[not color] & own_center
    if not targets:
        return
    support_pieces = pawns | board.pieces_mask(chess.QUEEN, color)
    central_files = chess.BB_FILE_D | chess.BB_FILE_E
    forward = 8 if color else -8
    for move in board.generate_legal_moves(from_mask=pawns):
        source, landing = move.from_square, move.to_square
        if board.is_capture(move):
            if chess.BB_SQUARES[landing] & targets:
                yield Explanation(
                    move, "pawn_captures_piece_in_own_center",
                    ("A pawn takes an opposing piece that advanced into its side of the center.",),
                    bindings=(("capture_square", landing),),
                    lines=((move,),),
                )
                child = context.child(move)
                knight_support = child.attackers_mask(color, landing) & board.knights
                if knight_support:
                    yield Explanation(
                        move, "knight_backs_capture_in_own_center",
                        ("A knight guards the pawn after it captures in its own side of the center.",),
                        bindings=(("pawn", landing), ("knight", chess.lsb(knight_support))),
                        lines=((move,),),
                    )
            continue
        if not chess.BB_SQUARES[source] & home_rank & central_files or landing - source != forward:
            continue
        contested = chess.BB_PAWN_ATTACKS[color][landing] & targets
        if not contested:
            continue
        child = context.child(move)
        support = child.attackers_mask(color, landing) & support_pieces
        if support:
            yield Explanation(
                move, "supported_pawn_challenges_piece_in_own_center",
                ("A one-square advance on a central file attacks an opposing piece.",
                 "A pawn or queen supports the advancing pawn."),
                bindings=(("pawn", landing), ("target", chess.lsb(contested)), ("support", chess.lsb(support))),
                lines=((move,),),
            )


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


def pawn_chases_bishop_pinning_knight(context):
    board = context.board
    color = board.turn
    home = chess.BB_RANK_2 if color else chess.BB_RANK_7
    pawns = board.pieces_mask(chess.PAWN, color)
    queens = board.pieces_mask(chess.QUEEN, color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    if not queens or not knights or not enemy_bishops or not any(board.generate_castling_moves()):
        return
    forward = 8 if color else -8
    for move in board.generate_legal_moves(from_mask=pawns & home & (chess.BB_FILE_A | chess.BB_FILE_H)):
        landing = move.to_square
        targets = chess.BB_PAWN_ATTACKS[color][landing] & enemy_bishops
        if landing - move.from_square != forward or not targets:
            continue
        child = context.child(move)
        if not child.attackers_mask(color, landing) & pawns:
            continue
        for bishop in chess.scan_forward(targets):
            for queen in chess.scan_forward(queens):
                screen = chess.between(bishop, queen) & board.occupied
                if screen.bit_count() == 1 and screen & knights & board.attacks_mask(bishop):
                    yield Explanation(
                        move, "pawn_chases_bishop_pinning_knight",
                        ("A pawn-backed advance challenges the bishop pin before the king castles.",),
                        bindings=(("pawn", landing), ("bishop", bishop), ("knight", chess.lsb(screen)),
                                  ("queen", queen)),
                        lines=((move,),),
                    )


def edge_pawn_challenges_bishop_pin_to_king(context):
    board = context.board
    color = board.turn
    home = chess.BB_RANK_2 if color else chess.BB_RANK_7
    pawns = board.pieces_mask(chess.PAWN, color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    forward = 8 if color else -8
    for move in board.generate_legal_moves(from_mask=pawns & home & (chess.BB_FILE_A | chess.BB_FILE_H)):
        target = move.to_square
        challenged = chess.BB_PAWN_ATTACKS[color][target] & enemy_bishops
        if target - move.from_square != forward or not challenged:
            continue
        child = context.child(move)
        if not child.attackers_mask(color, target) & pawns:
            continue
        for bishop in chess.scan_forward(challenged):
            pinned = board.attacks_mask(bishop) & knights
            for knight in chess.scan_forward(pinned):
                if not bishop_pins_knight_to_king(board, color, bishop, knight):
                    continue
                defended = board.attacks_mask(knight) & pawns & CENTER
                if any(board.attackers_mask(not color, pawn) & enemy_pawns for pawn in chess.scan_forward(defended)):
                    continue
                yield Explanation(
                    move, "edge_pawn_challenges_bishop_pin_to_king",
                    ("A neighboring pawn supports the advance against the bishop pinning the knight to its king.",),
                    bindings=(("pawn", target), ("bishop", bishop), ("knight", knight)),
                    lines=((move,),),
                )


def pawn_capture_invites_adjacent_bishop_recapture(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color) & CENTER
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    opposing_third = chess.BB_RANK_6 if color else chess.BB_RANK_3
    for move in board.generate_legal_captures(from_mask=pawns, to_mask=opposing_third):
        child = context.child(move)
        for reply in child.generate_legal_captures(from_mask=enemy_bishops,
                                                   to_mask=chess.BB_SQUARES[move.to_square]):
            if chess.square_distance(reply.from_square, reply.to_square) == 1:
                yield Explanation(
                    move, "pawn_capture_invites_adjacent_bishop_recapture",
                    ("The advanced pawn captures and offers a recapture to an adjacent opposing bishop.",),
                    bindings=(("capture_square", move.to_square), ("bishop", reply.from_square)),
                    lines=((move, reply),),
                )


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


def pawn_reinforces_attacked_center(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    central_pawns = pawns & CENTER
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    if not central_pawns or not (enemy_pawns or enemy_knights):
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
        for capture in child.generate_legal_captures(from_mask=enemy_pawns | enemy_knights, to_mask=attacked):
            recapture = chess.Move(move.to_square, capture.to_square)
            replied = play(child, capture)
            if not replied.is_legal(recapture):
                continue
            if chess.BB_SQUARES[capture.from_square] & enemy_knights:
                existing = pawns & ~chess.BB_SQUARES[move.from_square]
                if any(replied.generate_legal_captures(from_mask=existing, to_mask=chess.BB_SQUARES[capture.to_square])):
                    continue
                yield Explanation(
                    move, "pawn_defends_center_against_knight_capture",
                    ("The advance supplies the first pawn recapture if an opposing knight takes the central pawn.",),
                    bindings=(("support", move.to_square), ("center", capture.to_square),
                              ("attacking_knight", capture.from_square)),
                    lines=((move, capture, recapture),),
                )
                continue
            reinforcements.append((move, capture, recapture))
            yield Explanation(
                move, "pawn_reinforces_attacked_center",
                ("The advancing pawn can recapture if an opposing pawn takes the friendly central pawn.",),
                bindings=(("support", move.to_square), ("center", capture.to_square),
                          ("attacking_pawn", capture.from_square)),
                lines=((move, capture, recapture),),
            )

    for move, capture, recapture in reinforcements:
        alternatives = {
            alternative.to_square for alternative, attack, _ in reinforcements
            if alternative != move and attack.to_square == capture.to_square
        }
        if not alternatives:
            continue
        child = context.child(move)
        home = chess.BB_RANK_1 if color else chess.BB_RANK_8
        for bishop in board.pieces(chess.BISHOP, color) & home:
            for square in (child.attacks(bishop) & board.attacks(bishop)) & chess.SquareSet(alternatives):
                yield Explanation(
                    move, "pawn_support_preserves_home_bishop_diagonal",
                    ("The pawn supports the center while keeping a home bishop's development diagonal open.",),
                    bindings=(("bishop", bishop), ("open_square", square), ("support", move.to_square)),
                    lines=((move, capture, recapture),),
                )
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


def bishop_develops_against_center_pressure(context):
    board = context.board
    color = board.turn
    home_rank = chess.BB_RANK_1 if color else chess.BB_RANK_8
    bishops = board.pieces_mask(chess.BISHOP, color) & home_rank
    central_pawns = board.pieces_mask(chess.PAWN, color) & CENTER
    pressing_knights = chess.SquareSet(knight for knight in board.pieces(chess.KNIGHT, not color)
                                      if chess.BB_KNIGHT_ATTACKS[knight] & central_pawns)
    king = board.king(not color)
    if not pressing_knights:
        return
    for move in board.generate_legal_moves(from_mask=bishops):
        if board.is_capture(move):
            continue
        child = context.child(move)
        new_attacks = child.attacks(move.to_square) - board.attacks(move.from_square)
        for knight in new_attacks & pressing_knights:
            facts = ("The bishop leaves its back rank and attacks a knight that threatens a friendly central pawn.",)
            if (king is not None and child.is_pinned(not color, knight)
                    and chess.between(move.to_square, king) & chess.BB_SQUARES[knight]):
                facts += ("The knight is pinned to its king.",)
            yield Explanation(
                move, "bishop_develops_against_center_pressure", facts,
                bindings=(("bishop", move.to_square), ("knight", knight),
                          ("central_pawn", chess.lsb(chess.BB_KNIGHT_ATTACKS[knight] & central_pawns))),
                lines=((move,),),
            )


def flank_pawn_prepares_bishop(context):
    board = context.board
    color = board.turn
    home_rank = 0 if color else 7
    pawn_rank = 1 if color else 6
    step = 8 if color else -8
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    for file in (1, 6):
        inward = 1 if file == 1 else -1
        bishop = chess.square(file + inward, home_rank)
        if board.piece_at(bishop) != chess.Piece(chess.BISHOP, color):
            continue
        source = chess.square(file, pawn_rank)
        move = chess.Move(source, source + step)
        if not (pawns & chess.BB_SQUARES[source] and board.is_legal(move) and not board.is_capture(move)):
            continue
        inside_files = sum(chess.BB_FILES[file + inward * distance] for distance in range(2, 5))
        if not board.attacks_mask(bishop) & pawns & inside_files:
            continue
        child = context.child(move)
        landing = move.to_square
        covered = chess.BB_PAWN_ATTACKS[color][landing] & chess.BB_FILES[file + inward]
        enemy_home = 7 - home_rank
        enemy_king_castled = child.king(not color) in (
            chess.square(6, enemy_home), chess.square(2, enemy_home),
        ) and not child.has_castling_rights(not color)
        flank_captures = child.generate_legal_captures(
            from_mask=enemy_pawns, to_mask=covered & pawns if enemy_king_castled else chess.BB_EMPTY,
        )
        for take in flank_captures:
            recapture = chess.Move(landing, take.to_square)
            if play(child, take).is_legal(recapture):
                yield Explanation(
                    move, "flank_pawn_opens_bishop_and_backs_exchange",
                    ("The pawn opens a diagonal for the bishop and can recapture on the adjacent pawn's square.",
                     "The opposing king is already in its castled position."),
                    bindings=(("bishop", bishop), ("covered_pawn", take.to_square)),
                    lines=((move, take, recapture),),
                )
        edge = chess.square(file - inward, pawn_rank)
        break_source = chess.square(file + inward, pawn_rank)
        break_move = chess.Move(break_source, break_source + 2 * step)
        if (pawns & chess.BB_SQUARES[edge] and pawns & chess.BB_SQUARES[break_source]
                and board.is_legal(break_move) and not any(board.generate_castling_moves())):
            for square in chess.scan_forward(covered):
                attackers = child.attackers(not color, square) & chess.SquareSet(enemy_pawns)
                if any(child.attackers_mask(not color, pawn) & enemy_pawns for pawn in attackers):
                    yield Explanation(
                        move, "flank_pawn_opens_bishop_and_covers_break",
                        ("The edge pawn backs the opening advance, which also guards the adjacent pawn's double step.",),
                        bindings=(("bishop", bishop), ("break_square", square)),
                        lines=((move,), (break_move,)),
                    )


def bishop_pins_knight_guarding_contested_pawn(context):
    board = context.board
    color = board.turn
    for pawn in board.pieces(chess.PAWN, not color) & CENTER:
        if not board.attackers_mask(color, pawn):
            continue
        knights = board.attackers(not color, pawn) & board.pieces(chess.KNIGHT, not color)
        if not knights:
            continue
        for move in board.generate_legal_moves(from_mask=board.pieces_mask(chess.BISHOP, color)):
            child = context.child(move)
            for knight in child.attacks(move.to_square) & knights:
                for queen in child.pieces(chess.QUEEN, not color):
                    if chess.between(move.to_square, queen) & child.occupied != chess.BB_SQUARES[knight]:
                        continue
                    yield Explanation(
                        move, "bishop_pins_knight_guarding_contested_pawn",
                        ("The bishop pins to the queen a knight that guards a central pawn under attack.",),
                        bindings=(("knight", knight), ("queen", queen), ("central_pawn", pawn)),
                        lines=((move,),),
                    )


def bishop_retreat_keeps_diagonal_off_pawn_file(context):
    board = context.board
    color = board.turn
    pawn_rank = 1 if color else 6
    pawns = board.pieces(chess.PAWN, color) & CENTER
    enemy_home_pawns = board.pieces_mask(chess.PAWN, not color) & (chess.BB_RANK_7 if color else chess.BB_RANK_2)
    if not pawns or not enemy_home_pawns or not any(board.generate_castling_moves()):
        return
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    for move in board.generate_legal_moves(from_mask=board.pieces_mask(chess.BISHOP, color),
                                           to_mask=chess.BB_RANKS[pawn_rank]):
        if board.is_capture(move) or not board.attackers_mask(not color, move.from_square) & enemy_knights:
            continue
        child = context.child(move)
        if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
            continue
        targets = board.attacks(move.from_square) & child.attacks(move.to_square) & enemy_home_pawns
        for target in targets:
            if not (chess.BB_SQUARES[target] & (chess.BB_FILE_G | chess.BB_FILE_H)):
                continue
            for pawn in pawns:
                file = chess.BB_FILES[chess.square_file(pawn)]
                alternative = board.attacks(move.from_square) & chess.between(move.from_square, move.to_square) & file
                if alternative and chess.square_distance(move.to_square, target) > chess.square_distance(move.from_square, target):
                    yield Explanation(
                        move, "bishop_retreat_keeps_diagonal_off_pawn_file",
                        ("The bishop evades the knight attack and keeps sight of the king's shelter.",
                         "The nearer retreat would leave the bishop on the central pawn's file."),
                        bindings=(("bishop", move.to_square), ("pawn", pawn), ("shelter_pawn", target)),
                        lines=((move,),),
                    )


def queen_defends_bishop_and_pressures_center(context):
    board = context.board
    color = board.turn
    opposing_bishops = board.pieces_mask(chess.BISHOP, not color)
    opposing_pawns = board.pieces_mask(chess.PAWN, not color) & CENTER
    own_bishops = board.pieces_mask(chess.BISHOP, color)
    for move in board.generate_legal_moves(from_mask=board.pieces_mask(chess.QUEEN, color)):
        if board.is_capture(move):
            continue
        child = context.child(move)
        file = chess.BB_FILES[chess.square_file(move.to_square)]
        targets = child.attacks_mask(move.to_square) & opposing_pawns & file
        if not targets:
            continue
        for take in child.generate_legal_captures(from_mask=opposing_bishops,
                                                  to_mask=child.attacks_mask(move.to_square) & own_bishops):
            reply = chess.Move(move.to_square, take.to_square)
            if not child.is_legal(chess.Move(take.from_square, move.to_square)) and play(child, take).is_legal(reply):
                yield Explanation(
                    move, "queen_defends_bishop_and_pressures_center",
                    ("The queen backs the attacked bishop against exchange while pressing a central pawn on its file.",),
                    bindings=(("bishop", take.to_square), ("center", chess.lsb(targets))),
                    lines=((move, take, reply),),
                )


def wing_gambit_opens_diagonal_for_remaining_bishop(context):
    board = context.board
    color = board.turn
    bishops = board.pieces(chess.BISHOP, color)
    home_rank = 0 if color else 7
    pawn_rank = 1 if color else 6
    step = 8 if color else -8
    bishop = chess.square(2, home_rank)
    if bishops != chess.SquareSet(chess.BB_SQUARES[bishop]):
        return
    source = chess.square(1, pawn_rank)
    edge = chess.square(0, pawn_rank)
    move = chess.Move(source, source + 2 * step)
    if (board.piece_at(source) != chess.Piece(chess.PAWN, color)
            or board.piece_at(edge) != chess.Piece(chess.PAWN, color) or not board.is_legal(move)):
        return
    child = context.child(move)
    opposing_pawns = child.pieces_mask(chess.PAWN, not color)
    contested = chess.BB_PAWN_ATTACKS[color][move.to_square] & opposing_pawns & chess.BB_FILE_C
    challenge = chess.Move(edge, edge + step)
    for square in chess.scan_forward(contested):
        take = chess.Move(square, move.to_square)
        if not child.is_legal(take):
            continue
        replied = play(child, take)
        if replied.is_legal(challenge):
            after = play(replied, challenge)
            acceptance = chess.Move(move.to_square, challenge.to_square)
            recapture = chess.Move(bishop, challenge.to_square)
            if after.is_legal(acceptance) and play(after, acceptance).is_legal(recapture):
                yield Explanation(
                    move, "wing_gambit_opens_diagonal_for_remaining_bishop",
                    ("The b-pawn challenges the opposing c-pawn and opens a path for the bishop.",
                     "If the pawn accepts both offers, the bishop recaptures on the opened diagonal."),
                    bindings=(("bishop", bishop), ("opposing_pawn", square)),
                    lines=((move, take, challenge, acceptance, recapture),),
                )


def attacked_knight_takes_pawn_supported_center(context):
    board = context.board
    color = board.turn
    king = board.king(not color)
    if king is None:
        return
    king_file = chess.square_file(king)
    shelter_rank = chess.BB_RANK_7 if color else chess.BB_RANK_2
    shelter = board.pieces_mask(chess.PAWN, not color) & shelter_rank
    shelter &= sum(chess.BB_FILES[file] for file in range(max(0, king_file - 1), min(8, king_file + 2)))
    pawns = board.pieces_mask(chess.PAWN, color)
    bishops = board.pieces_mask(chess.BISHOP, not color)
    for move in board.generate_legal_moves(from_mask=board.pieces_mask(chess.KNIGHT, color), to_mask=CENTER):
        if board.is_capture(move) or not board.attackers_mask(not color, move.from_square) & bishops:
            continue
        child = context.child(move)
        target = chess.BB_SQUARES[move.to_square]
        support = child.attackers_mask(color, move.to_square) & pawns
        pressured = chess.BB_KNIGHT_ATTACKS[move.to_square] & shelter
        if support and pressured and not any(child.generate_legal_captures(to_mask=target)):
            yield Explanation(
                move, "attacked_knight_takes_pawn_supported_center",
                ("The knight leaves the opposing bishop's diagonal for a pawn-supported central square.",
                 "From there it attacks a pawn in the king's shelter."),
                bindings=(("supporting_pawn", chess.lsb(support)), ("shelter_pawn", chess.lsb(pressured))),
                lines=((move,),),
            )


def pawn_exchanges_to_open_queen_file(context):
    board = context.board
    color = board.turn
    enemy_home = chess.BB_RANK_8 if color else chess.BB_RANK_1
    for move in board.generate_legal_captures(
            from_mask=board.pieces_mask(chess.PAWN, color) & CENTER,
            to_mask=board.pieces_mask(chess.PAWN, not color) & ~CENTER):
        child = context.child(move)
        file = chess.BB_FILES[chess.square_file(move.from_square)]
        for take in child.generate_legal_captures(
                from_mask=child.pieces_mask(chess.BISHOP, not color) & ~enemy_home,
                to_mask=chess.BB_SQUARES[move.to_square]):
            replied = play(child, take)
            for queen in replied.pieces(chess.QUEEN, color) & file:
                targets = (replied.attacks_mask(queen) & ~board.attacks_mask(queen)
                           & file & CENTER & replied.pieces_mask(chess.PAWN, not color))
                for target in chess.scan_forward(targets):
                    yield Explanation(
                        move, "pawn_exchanges_to_open_queen_file",
                        ("Exchanging the flank pawn with its bishop recapture opens the queen's file onto the remaining central pawn.",),
                        bindings=(("queen", queen), ("central_pawn", target)),
                        lines=((move, take),),
                    )


def minor_piece_recaptures_in_center(context):
    board = context.board
    color = board.turn
    advanced_rank = chess.BB_RANK_5 if color else chess.BB_RANK_4
    targets = board.pieces_mask(chess.PAWN, not color) & CENTER
    knights = board.pieces_mask(chess.KNIGHT, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    for move in board.generate_legal_captures(from_mask=knights, to_mask=targets):
        target = chess.BB_SQUARES[move.to_square]
        if not any(board.generate_legal_captures(from_mask=bishops, to_mask=target)):
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=child.pieces_mask(chess.KNIGHT, not color), to_mask=target):
            for reply in play(child, take).generate_legal_captures(from_mask=bishops, to_mask=target):
                yield Explanation(
                    move, "knight_takes_center_pawn_to_keep_bishop",
                    ("The knight can take first so a bishop remains after the opposing knight exchanges.",),
                    bindings=(("center", move.to_square), ("bishop", reply.from_square)),
                    lines=((move, take, reply),),
                )
    for move in board.generate_legal_captures(
            from_mask=board.pieces_mask(chess.PAWN, color) & CENTER, to_mask=targets & advanced_rank):
        child = context.child(move)
        opposing_minors = child.occupied_co[not color] & (child.knights | child.bishops)
        for take in child.generate_legal_captures(from_mask=opposing_minors, to_mask=chess.BB_SQUARES[move.to_square]):
            for reply in play(child, take).generate_legal_captures(
                    from_mask=knights, to_mask=chess.BB_SQUARES[move.to_square]):
                yield Explanation(
                    move, "pawn_captures_advanced_pawn_with_knight_recapture",
                    ("A central pawn can take the advanced pawn and a knight can recapture if a minor piece replies.",),
                    bindings=(("center", move.to_square), ("knight", reply.from_square)),
                    lines=((move, take, reply),),
                )


def castles_behind_pawn_shelter(context):
    board = context.board
    color = board.turn
    shelter_ranks = (chess.BB_RANK_2 | chess.BB_RANK_3) if color else (chess.BB_RANK_6 | chess.BB_RANK_7)
    shelter = board.pieces_mask(chess.PAWN, color) & shelter_ranks
    for move in board.generate_castling_moves():
        child = context.child(move)
        king = child.king(color)
        file = chess.square_file(king)
        if not board.is_check():
            passed = play(board, chess.Move.null())
            knights = board.pieces_mask(chess.KNIGHT, not color)
            for entry in passed.generate_legal_moves(from_mask=knights):
                if passed.gives_check(entry) and not any(
                        child.gives_check(reply) for reply in child.generate_legal_moves(from_mask=knights)):
                    yield Explanation(
                        move, "castling_takes_king_out_of_knight_check",
                        ("Castling moves the king away from an opposing knight's available checks.",),
                        bindings=(("king", king), ("knight", entry.from_square)),
                        lines=((move,),),
                    )
        if board.is_queenside_castling(move) and board.has_kingside_castling_rights(color):
            rook = king + 1
            rook_file = chess.BB_FILES[chess.square_file(rook)]
            queen_line = child.attacks_mask(rook) & child.pieces_mask(chess.QUEEN, color) & rook_file
            opposed = board.pieces_mask(chess.QUEEN, not color) & rook_file
            if shelter & chess.BB_FILES[file - 1] and queen_line and opposed:
                yield Explanation(
                    move, "queenside_castling_connects_rook_and_queen",
                    ("Long castling keeps the b-pawn shelter and places the rook behind the queen on a contested file.",),
                    bindings=(("rook", rook), ("queen", chess.lsb(queen_line)), ("opposing_queen", chess.lsb(opposed))),
                    lines=((move,),),
                )
        if all(shelter & chess.BB_FILES[nearby] for nearby in range(file - 1, file + 2)):
            yield Explanation(
                move, "castles_behind_pawn_shelter",
                ("Castling brings the king behind nearby friendly pawns on its file and both adjoining files.",),
                bindings=(("king", king),),
                lines=((move,),),
            )
            pawns = board.pieces_mask(chess.PAWN, color)
            enemy_pawns = board.pieces_mask(chess.PAWN, not color)
            for take in child.generate_legal_captures(from_mask=enemy_pawns, to_mask=pawns & CENTER):
                replied = play(child, take)
                for recapture in replied.generate_legal_captures(
                        from_mask=pawns, to_mask=chess.BB_SQUARES[take.to_square]):
                    yield Explanation(
                        move, "castling_keeps_pawn_recapture_in_center",
                        ("The king can castle while a friendly pawn remains able to recapture in the center.",),
                        bindings=(("king", king), ("central_pawn", take.to_square)),
                        lines=((move, take, recapture),),
                    )
            supported_capture = next(
                (match for match in pawn_challenges_piece_in_own_center(context)
                 if match.rule == "knight_backs_capture_in_own_center"), None
            )
            if supported_capture:
                yield Explanation(
                    move, "castling_leaves_supported_center_capture",
                    ("Castling postpones an immediate pawn capture in the center that a knight supports.",),
                    bindings=(("king", king), ("alternative_capture", supported_capture.move.to_square)),
                    lines=((move,), *supported_capture.lines),
                )


def edge_pawn_covers_knight_entry(context):
    board = context.board
    color = board.turn
    king = board.king(color)
    home_rank = chess.BB_RANK_1 if color else chess.BB_RANK_8
    if king is None or not chess.BB_SQUARES[king] & home_rank:
        return

    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    if not enemy_knights:
        return
    enemy_heavy = (board.queens | board.rooks) & board.occupied_co[not color]
    if not any(board.attacks_mask(square) & home_rank & chess.BB_FILES[chess.square_file(square)]
               for square in chess.scan_forward(enemy_heavy)):
        return

    home_pawns = chess.BB_RANK_2 if color else chess.BB_RANK_7
    pawns = board.pieces_mask(chess.PAWN, color) & home_pawns
    edge_files = chess.BB_FILE_A | chess.BB_FILE_H
    forward = 8 if color else -8
    for move in board.generate_legal_moves(from_mask=pawns & edge_files):
        if move.to_square - move.from_square != forward:
            continue
        file = chess.square_file(move.from_square)
        inward = 1 if file == 0 else -1
        if abs(chess.square_file(king) - file) > 2:
            continue
        if not all(pawns & chess.BB_FILES[file + inward * delta] for delta in (1, 2)):
            continue
        covered = chess.lsb(chess.BB_PAWN_ATTACKS[color][move.to_square])
        knight_sources = chess.BB_KNIGHT_ATTACKS[covered] & enemy_knights
        if knight_sources and board.piece_at(covered) is None:
            child = context.child(move)
            if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
                continue
            yield Explanation(
                move, "edge_pawn_covers_knight_entry",
                ("The edge pawn covers a square the opposing knight could reach.",
                 "The other shelter pawns stay home while an opposing heavy piece has a line to the back rank."),
                bindings=(("pawn", move.to_square), ("covered_square", covered),
                          ("knight", chess.lsb(knight_sources))),
                lines=((move,),),
            )


def bishop_develops_behind_flank_pawn(context):
    board = context.board
    color = board.turn
    home_rank = chess.BB_RANK_1 if color else chess.BB_RANK_8
    pawn_rank = chess.BB_RANK_2 if color else chess.BB_RANK_7
    flank_files = chess.BB_FILE_B | chess.BB_FILE_G
    bishops = board.pieces_mask(chess.BISHOP, color) & home_rank
    pawns = board.pieces_mask(chess.PAWN, color)
    forward = 8 if color else -8
    enemy_home = chess.BB_RANK_8 if color else chess.BB_RANK_1
    enemy_king = board.king(not color)
    king_pawn = None
    if enemy_king is not None and chess.BB_SQUARES[enemy_king] & enemy_home:
        shield_square = enemy_king - forward
        if board.piece_at(shield_square) == chess.Piece(chess.PAWN, not color):
            king_pawn = shield_square
    for move in board.generate_legal_moves(from_mask=bishops, to_mask=pawn_rank & flank_files):
        if board.is_capture(move):
            continue
        landing = move.to_square
        shield = landing + forward
        if chess.BB_SQUARES[shield] & pawns and board.attackers_mask(color, shield) & pawns:
            yield Explanation(
                move, "bishop_develops_behind_flank_pawn",
                ("The bishop develops behind an advanced flank pawn that another pawn protects.",),
                bindings=(("bishop", landing), ("flank_pawn", shield)),
                lines=((move,),),
            )
            if (king_pawn is not None
                    and abs(chess.square_file(king_pawn) - chess.square_file(landing))
                    == abs(chess.square_rank(king_pawn) - chess.square_rank(landing))):
                yield Explanation(
                    move, "developing_bishop_diagonal_reaches_king_shelter",
                    ("The bishop's diagonal points toward the pawn in front of the opposing king.",),
                    bindings=(("bishop", landing), ("king_pawn", king_pawn)),
                    lines=((move,),),
                )


def bishop_develops_on_flank_to_offer_exchange(context):
    board = context.board
    color = board.turn
    home_rank = chess.BB_RANK_1 if color else chess.BB_RANK_8
    bishops = board.pieces_mask(chess.BISHOP, color) & home_rank
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    edge = chess.BB_FILE_A | chess.BB_FILE_H
    if not bishops or not knights or not enemy_bishops:
        return
    for move in board.generate_legal_moves(from_mask=bishops, to_mask=edge):
        if board.is_capture(move):
            continue
        square = chess.BB_SQUARES[move.to_square]
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=enemy_bishops, to_mask=square):
            reply = next(play(child, take).generate_legal_captures(from_mask=knights, to_mask=square), None)
            if reply:
                yield Explanation(
                    move, "bishop_develops_on_flank_to_offer_exchange",
                    ("The bishop develops to challenge the opposing bishop and a knight can recapture.",),
                    bindings=(("bishop", move.to_square), ("opposing_bishop", take.from_square),
                              ("covering_knight", reply.from_square)),
                    lines=((move, take, reply),),
                )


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
                child = context.child(move)
                if not any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
                    yield Explanation(
                        move, "knight_develops_without_screening_queen_bishop",
                        ("The knight covers two pawns and keeps the queen's line to the bishop clear.",
                         "The line supports the bishop in the current confrontation."),
                        bindings=(("knight", move.to_square), ("queen", queen), ("bishop", bishop)),
                        lines=((move,),),
                    )


def king_steps_behind_pawn_to_open_rook_lane(context):
    board = context.board
    color = board.turn
    king = board.king(color)
    if king is None or board.is_check():
        return
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    if not chess.BB_SQUARES[king] & home:
        return
    rooks = board.pieces_mask(chess.ROOK, color) & home
    pawns = board.pieces_mask(chess.PAWN, color)
    queens = board.pieces(chess.QUEEN, not color)
    if rooks.bit_count() < 2:
        return
    forward = 8 if color else -8
    king_file = chess.BB_FILES[chess.square_file(king)]
    retreat = chess.Move(king, king + forward)
    if retreat not in board.legal_moves or not pawns & chess.BB_SQUARES[retreat.to_square + forward]:
        return
    child = context.child(retreat)
    for queen in queens:
        file = chess.BB_FILES[chess.square_file(queen)]
        if file & king_file:
            continue
        square = chess.lsb(file & home)
        if square not in child.attacks(queen):
            continue
        for rook in chess.scan_forward(child.attackers_mask(color, square) & rooks):
            if chess.between(rook, square) & board.occupied == chess.BB_SQUARES[king]:
                yield Explanation(
                    retreat, "king_steps_behind_pawn_to_open_rook_lane",
                    ("The king steps behind its pawn and frees a rook to contest the opposing queen's file.",),
                    bindings=(("king", retreat.to_square), ("rook", rook), ("entry_square", square)),
                    lines=((retreat,),),
                )


def flank_pawn_captures_to_open_doubled_pawn_file(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    flank = chess.BB_ALL & ~(chess.BB_FILE_D | chess.BB_FILE_E)
    for move in board.generate_legal_captures(from_mask=pawns & flank, to_mask=enemy_pawns & CENTER):
        file = chess.BB_FILES[chess.square_file(move.from_square)]
        doubled = file & enemy_pawns
        if doubled.bit_count() < 2:
            continue
        child = context.child(move)
        for reply in child.generate_legal_captures(from_mask=doubled, to_mask=chess.BB_SQUARES[move.to_square]):
            yield Explanation(
                move, "flank_pawn_captures_to_open_doubled_pawn_file",
                ("The flank pawn captures in the center.",
                 "Recapturing with the forward doubled pawn leaves the rear pawn on a half-open file."),
                bindings=(("captured_pawn", move.to_square), ("recapturing_pawn", reply.from_square)),
                lines=((move, reply),),
            )


def supported_pawn_break_against_locked_center(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    queens = board.pieces_mask(chess.QUEEN, color)
    if not knights or not queens:
        return
    forward = 8 if color else -8
    for move in board.generate_legal_moves(from_mask=pawns, to_mask=CENTER):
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


def bishop_checks_to_induce_flank_pawn_block(context):
    board = context.board
    color = board.turn
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    enemy_home = chess.BB_RANK_7 if color else chess.BB_RANK_2
    bishops = board.pieces_mask(chess.BISHOP, color) & home
    queens = board.pieces_mask(chess.QUEEN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    knights = board.pieces_mask(chess.KNIGHT, not color)
    queen_pressures_shelter = any(board.attackers_mask(not color, pawn) & knights
                                 for queen in chess.scan_forward(queens)
                                 for pawn in queen_targets_pawn_in_front_of_corner_rook(board, queen, color))
    if not bishops or not queen_pressures_shelter:
        return
    forward = -8 if color else 8
    for move in board.generate_legal_moves(from_mask=bishops):
        if move not in context.checking_moves or board.is_capture(move):
            continue
        child = context.child(move)
        if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
            continue
        for block in child.generate_legal_moves(from_mask=enemy_pawns & enemy_home):
            square = block.to_square
            if square - block.from_square != forward:
                continue
            blocked = play(child, block)
            if blocked.attackers_mask(not color, square) & enemy_pawns:
                continue
            for retreat in blocked.generate_legal_moves(from_mask=chess.BB_SQUARES[move.to_square]):
                after = play(blocked, retreat)
                if after.attacks_mask(retreat.to_square) & knights:
                    yield Explanation(
                        move, "bishop_checks_to_induce_flank_pawn_block",
                        ("The bishop checks while the queen pressures the shelter.",
                         "If the flank pawn blocks, it gives up its double advance and the bishop can retreat to attack a knight."),
                        bindings=(("bishop", move.to_square), ("blocking_pawn", square)),
                        lines=((move, block, retreat),),
                    )
                    break


def pawn_capture_forms_central_pair(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    central_pawns = pawns & CENTER
    for move in board.generate_legal_captures(from_mask=pawns):
        landing = move.to_square
        adjacent = (chess.BB_SQUARES[landing] << 1) & ~chess.BB_FILE_A
        adjacent |= (chess.BB_SQUARES[landing] >> 1) & ~chess.BB_FILE_H
        adjacent &= central_pawns & ~chess.BB_SQUARES[move.from_square]
        if adjacent:
            yield Explanation(
                move, "pawn_capture_forms_central_pair",
                ("The capture places a pawn alongside a friendly central pawn.",),
                bindings=(("landing", landing), ("central_pawn", chess.lsb(adjacent))),
                lines=((move,),),
            )


def pawn_break_supported_by_bishop_and_queen(context):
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
    for move in board.generate_legal_moves(from_mask=pawns, to_mask=CENTER):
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


def queen_guards_center_pawn_and_attacked_knight(context):
    board = context.board
    color = board.turn
    pawns = board.pieces(chess.PAWN, color) & CENTER
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    knights = board.pieces_mask(chess.KNIGHT, color) & CENTER
    bishops = board.pieces_mask(chess.BISHOP, color)
    for pawn in pawns:
        for knight in board.attacks(pawn) & knights:
            if not board.attackers_mask(not color, knight) & enemy_knights:
                continue
            for move in board.generate_legal_moves(from_mask=board.pieces_mask(chess.QUEEN, color)):
                current = board.attacks(move.from_square)
                if (board.is_capture(move) or pawn not in current or knight in current
                        or not board.attackers_mask(color, move.from_square) & bishops):
                    continue
                child = context.child(move)
                queen_attacks = child.attacks(move.to_square)
                if pawn not in queen_attacks or knight not in queen_attacks:
                    continue
                if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
                    continue
                yield Explanation(
                    move, "queen_guards_center_pawn_and_attacked_knight",
                    ("The queen keeps the central pawn covered and adds a defender to the knight it supports.",),
                    bindings=(("pawn", pawn), ("knight", knight)),
                    lines=((move,),),
                )


def pawn_capture_opens_backed_queen_exchange(context):
    board = context.board
    color = board.turn
    queens = board.pieces(chess.QUEEN, color)
    opposing_queens = board.pieces_mask(chess.QUEEN, not color)
    rooks = board.pieces_mask(chess.ROOK, color)
    if not queens or not opposing_queens or not rooks:
        return
    for move in board.generate_legal_captures(
            from_mask=board.pieces_mask(chess.PAWN, color) & CENTER,
            to_mask=board.pieces_mask(chess.PAWN, not color)):
        file = chess.BB_FILES[chess.square_file(move.from_square)]
        child = context.child(move)
        for queen in queens & file:
            if not child.attackers_mask(color, queen) & rooks & file:
                continue
            targets = child.attacks_mask(queen) & opposing_queens & file
            for take in child.generate_legal_captures(from_mask=targets, to_mask=chess.BB_SQUARES[queen]):
                for recapture in play(child, take).generate_legal_captures(
                        from_mask=rooks & file, to_mask=chess.BB_SQUARES[queen]):
                    yield Explanation(
                        move, "pawn_capture_opens_backed_queen_exchange",
                        ("The pawn takes while opening the file between the two queens.",
                         "The rook behind the queen can recapture if the opposing queen trades."),
                        bindings=(("queen", queen), ("rook", recapture.from_square)),
                        lines=((move, take, recapture),),
                    )


def rooks_on_central_files(context):
    board = context.board
    color = board.turn
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    files = chess.BB_FILE_D | chess.BB_FILE_E
    rooks = board.pieces_mask(chess.ROOK, color) & home
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    shelter = board.pieces_mask(chess.PAWN, color)
    queen = board.pieces_mask(chess.QUEEN, color)
    enemy_queen = board.pieces_mask(chess.QUEEN, not color)
    forward = 8 if color else -8
    king = board.king(color)
    if king is None or not chess.BB_SQUARES[king] & home:
        return
    for move in board.generate_legal_moves(from_mask=rooks, to_mask=files & home):
        landing = move.to_square
        if board.is_capture(move):
            continue
        child = context.child(move)
        file = chess.BB_FILES[chess.square_file(landing)]
        queen_line = child.attacks_mask(landing) & queen & file
        opposing_queen = enemy_queen & file
        if (chess.square_file(move.from_square) < chess.square_file(landing)
                and chess.square_file(king) >= 5 and queen_line and opposing_queen):
            between_queens = chess.between(chess.lsb(queen_line), chess.lsb(opposing_queen))
            for other in board.generate_legal_moves(from_mask=rooks, to_mask=chess.BB_SQUARES[landing]):
                if (between_queens & board.pawns & CENTER and not between_queens & (board.occupied & ~board.pawns)
                        and abs(chess.square_file(other.from_square) - chess.square_file(king)) == 1):
                    yield Explanation(
                        move, "far_rook_backs_queen_on_contested_file",
                        ("The queenside rook backs the queen on the contested file and keeps the other rook beside the king.",),
                        bindings=(("queen", chess.lsb(queen_line)), ("retained_rook", other.from_square)),
                        lines=((move,), (other,)),
                    )
        bishops_in_line = child.attacks_mask(landing) & board.pieces_mask(chess.BISHOP, color) & file
        if bishops_in_line and not enemy_rooks & file and not (queen or enemy_queen):
            enemy_home = chess.BB_RANK_8 if color else chess.BB_RANK_1
            for reply in child.generate_legal_moves(from_mask=enemy_rooks & enemy_home, to_mask=file & enemy_home):
                contested = play(child, reply).attacks_mask(reply.to_square) & bishops_in_line
                if contested:
                    yield Explanation(
                        move, "rook_backs_bishop_on_contestable_file",
                        ("The rook guards the bishop on a central file the opposing rook can contest.",),
                        bindings=(("bishop", chess.lsb(contested)), ("opposing_rook", reply.to_square)),
                        lines=((move, reply),),
                    )
        if (abs(chess.square_file(move.from_square) - chess.square_file(king)) == 1
                and chess.BB_SQUARES[move.from_square + forward] & shelter
                and child.attackers_mask(color, landing) & queen):
            yield Explanation(
                move, "sheltered_king_rook_centralizes",
                ("The rook beside the king moves to a central file under queen support.",
                 "A friendly pawn remains in front of the rook's old square."),
                bindings=(("rook", landing), ("shelter_pawn", move.from_square + forward)),
                lines=((move,),),
            )
        opposing_rooks = enemy_rooks & chess.BB_FILES[chess.square_file(landing)]
        if opposing_rooks:
            yield Explanation(
                move, "rook_opposes_rook_on_central_file",
                ("The rook takes a central file already occupied by an opposing rook.",),
                bindings=(("rook", landing), ("opposing_rook", chess.lsb(opposing_rooks))),
                lines=((move,),),
            )
            direct_targets = child.attacks_mask(landing) & opposing_rooks
            if direct_targets:
                yield Explanation(
                    move, "rook_attacks_opposing_rook_on_central_file",
                    ("The rook's line to the opposing rook on the central file is clear.",),
                    bindings=(("rook", landing), ("opposing_rook", chess.lsb(direct_targets))),
                    lines=((move,),),
                )


def rook_attacks_queen_and_keeps_adjacent_rook(context):
    board = context.board
    color = board.turn
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    rooks = board.pieces_mask(chess.ROOK, color) & home
    if rooks.bit_count() < 2:
        return
    for queen in board.pieces(chess.QUEEN, not color):
        file = chess.BB_FILES[chess.square_file(queen)]
        square = file & home
        for move in board.generate_legal_moves(from_mask=rooks, to_mask=square):
            if board.is_capture(move):
                continue
            landing = move.to_square
            beside = rooks & chess.BB_CORNERS & chess.BB_KING_ATTACKS[landing]
            if not beside or beside & chess.BB_SQUARES[move.from_square]:
                continue
            child = context.child(move)
            take = chess.Move(queen, landing)
            if take not in child.legal_moves:
                continue
            reply = next(play(child, take).generate_legal_captures(from_mask=beside, to_mask=square), None)
            if reply:
                yield Explanation(
                    move, "rook_attacks_queen_and_keeps_adjacent_rook",
                    ("The rook attacks the queen along its file and the corner rook stays beside it.",
                     "The corner rook can recapture if the queen takes."),
                    bindings=(("rook", landing), ("queen", queen), ("covering_rook", reply.from_square)),
                    lines=((move, take, reply),),
                )


def rook_backs_attacked_pawn_on_contested_file(context):
    board = context.board
    color = board.turn
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    rooks = board.pieces_mask(chess.ROOK, color) & home
    other_rooks = board.pieces_mask(chess.ROOK, not color)
    queens = board.pieces_mask(chess.QUEEN, not color)
    pawns = board.pieces_mask(chess.PAWN, color) & CENTER
    for pawn in chess.scan_forward(pawns):
        file = chess.BB_FILES[chess.square_file(pawn)]
        if not (other_rooks & file and board.attackers_mask(not color, pawn) & queens):
            continue
        for move in board.generate_legal_moves(from_mask=rooks, to_mask=home & file):
            if board.is_capture(move):
                continue
            child = context.child(move)
            if child.attacks_mask(move.to_square) & chess.BB_SQUARES[pawn]:
                yield Explanation(
                    move, "rook_backs_attacked_pawn_on_contested_file",
                    ("The rook stays behind a pawn attacked by the queen on a file contested by an opposing rook.",),
                    bindings=(("rook", move.to_square), ("pawn", pawn)),
                    lines=((move,),),
                )


def king_side_rook_lines_up_behind_bishop(context):
    board = context.board
    color = board.turn
    king = board.king(color)
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    rooks = board.pieces_mask(chess.ROOK, color) & home
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    queens = board.pieces_mask(chess.QUEEN, color)
    center_files = chess.BB_FILE_D | chess.BB_FILE_E
    if king is None or rooks.bit_count() < 2 or not (home & chess.BB_SQUARES[king]):
        return
    for move in board.generate_legal_moves(from_mask=rooks, to_mask=home & center_files):
        source, target = move.from_square, move.to_square
        if abs(chess.square_file(source) - chess.square_file(king)) != 1 or board.is_capture(move):
            continue
        target_mask = chess.BB_SQUARES[target]
        if not any(board.generate_legal_moves(from_mask=rooks & ~chess.BB_SQUARES[source], to_mask=target_mask)):
            continue
        child = context.child(move)
        if any(child.generate_legal_captures(to_mask=queens)):
            continue
        file = chess.BB_FILES[chess.square_file(target)]
        for bishop in chess.scan_forward(child.attacks_mask(target) & bishops & file):
            for opposing_bishop in chess.scan_forward(enemy_bishops & file):
                if chess.between(target, opposing_bishop) & child.occupied != chess.BB_SQUARES[bishop]:
                    continue
                if child.attackers_mask(color, opposing_bishop) & knights:
                    yield Explanation(
                        move, "king_side_rook_lines_up_behind_bishop",
                        ("The rook beside the king supports its bishop and lines up with the bishop the knight attacks.",),
                        bindings=(("rook", target), ("friendly_bishop", bishop), ("opposing_bishop", opposing_bishop)),
                        lines=((move,),),
                    )


def bishop_steps_clear_of_two_rook_files(context):
    board = context.board
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    center_pawns = board.pieces_mask(chess.PAWN, color) & CENTER
    if rooks.bit_count() < 2 or not all((bishops, enemy_bishops, center_pawns)):
        return
    for bishop in chess.scan_forward(bishops):
        file = chess.BB_FILES[chess.square_file(bishop)]
        screened_rooks = board.attackers_mask(color, bishop) & rooks & file
        for rook in chess.scan_forward(screened_rooks):
            contested = enemy_bishops & file
            for other in chess.scan_forward(rooks & ~file):
                other_file = chess.BB_FILES[chess.square_file(other)]
                defended = board.attacks_mask(other) & center_pawns & other_file
                if not defended:
                    continue
                for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[bishop], to_mask=~other_file & chess.BB_ALL):
                    if board.is_capture(move):
                        continue
                    child = context.child(move)
                    threats = child.attacks_mask(rook) & contested
                    if threats and not any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
                        yield Explanation(
                            move, "bishop_steps_clear_of_two_rook_files",
                            ("The bishop clears one rook's line to the opposing bishop and leaves the other rook covering its pawn.",),
                            bindings=(("bishop", move.to_square), ("attacking_rook", rook), ("covering_rook", other)),
                            lines=((move,),),
                        )


def queen_retreats_from_contested_file(context):
    board = context.board
    color = board.turn
    queens = board.pieces_mask(chess.QUEEN, color)
    rooks = board.pieces_mask(chess.ROOK, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    if not queens or not rooks or not enemy_rooks:
        return
    knights = board.pieces(chess.KNIGHT, color)
    attacked_knights = chess.SquareSet(square for square in knights if board.attackers_mask(not color, square))
    home_pawns = chess.BB_RANK_2 if color else chess.BB_RANK_7
    advanced_pawns = board.pieces_mask(chess.PAWN, color) & ~home_pawns
    for move in board.generate_legal_moves(from_mask=queens):
        if board.is_capture(move):
            continue
        source, landing = move.from_square, move.to_square
        source_file = chess.BB_FILES[chess.square_file(source)]
        rearward = chess.square_rank(landing) < chess.square_rank(source) if color else (
            chess.square_rank(landing) > chess.square_rank(source)
        )
        if not rearward or chess.BB_SQUARES[landing] & source_file:
            continue
        if not (enemy_rooks & source_file and board.attackers_mask(color, source) & rooks & source_file):
            continue
        child = context.child(move)
        if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[landing])):
            continue
        attacks = child.attacks(landing)
        for knight in attacks & attacked_knights:
            yield Explanation(
                move, "queen_clears_rook_file_and_guards_attacked_knight",
                ("The queen steps off the rook's contested file and gives cover to an attacked knight.",),
                bindings=(("queen", landing), ("knight", knight)),
                lines=((move,),),
            )
        if board.attackers_mask(not color, source):
            landing_file = chess.BB_FILES[chess.square_file(landing)]
            for pawn in attacks & advanced_pawns & landing_file:
                if (pawn > landing) != color:
                    continue
                yield Explanation(
                    move, "attacked_queen_clears_rook_file_behind_pawn",
                    ("The threatened queen clears the rook's contested file and retreats behind an advanced pawn.",),
                    bindings=(("queen", landing), ("pawn", pawn)),
                    lines=((move,),),
                )
