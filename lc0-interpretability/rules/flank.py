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


def pawn_leaves_knight_attack_under_knight_cover(context):
    board = context.board
    color = board.turn
    forward = 8 if color else -8
    pawns = board.pieces_mask(chess.PAWN, color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    if not knights or not enemy_knights:
        return
    for move in board.generate_legal_moves(from_mask=pawns):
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


def pawn_prepares_rook_backed_break(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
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
    for move in board.generate_legal_moves(from_mask=pawns):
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


def central_pawn_captures_to_open_knight_square(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    if not knights or not enemy_knights:
        return
    central_pawns = pawns & (chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5)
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


def has_hanging_piece(context):
    board = context.board
    color = board.turn
    pieces = board.occupied_co[color] & ~(board.pawns | board.kings)
    opponent = board.copy(stack=False)
    opponent.turn = not color
    opponent.ep_square = None
    return any(not any(play(opponent, take).generate_legal_captures(to_mask=chess.BB_SQUARES[take.to_square]))
               for take in opponent.generate_legal_captures(to_mask=pieces))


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
        if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[target])):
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
        child = context.child(move)
        if not any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[target])):
            yield Explanation(
                move, "shelter_edge_pawn_locks_opposing_pawn",
                ("The double advance stops the opposing edge pawn and controls the adjacent square.",),
                bindings=(("pawn", target), ("blocked_pawn", opposing_square), ("covered_square", chess.lsb(cover))),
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
