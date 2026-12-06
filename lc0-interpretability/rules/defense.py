"""Consequences of legal check evasions."""

import chess

from .core import Explanation, Strength
from .geometry import mating_checks, play
from .material import queen_targets_pawn_in_front_of_corner_rook


PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def material_gain(board, move):
    captured = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
    promotion_gain = PIECE_VALUES[move.promotion] - PIECE_VALUES[chess.PAWN] if move.promotion else 0
    return PIECE_VALUES.get(captured, 0) + promotion_gain


def evasion_material_loss(context, move):
    board = context.board
    if board.piece_type_at(move.from_square) == chess.KING:
        return None
    gained = material_gain(board, move)
    child = context.child(move)
    target = chess.BB_SQUARES[move.to_square]
    for take in child.generate_legal_captures(to_mask=target):
        response = play(child, take)
        reply = max(response.generate_legal_captures(to_mask=target),
                    key=lambda capture: material_gain(response, capture), default=None)
        recovered = material_gain(response, reply) if reply else 0
        if material_gain(child, take) > gained + recovered:
            return (move, take, reply) if reply else (move, take)
    return None


# Tested-by: test_reasoning.MechanicsTests.test_defender_must_interpose_when_king_escape_allows_mate
def only_safe_evasion(context):
    board = context.board
    if not board.is_check():
        return
    safe, refuted = [], []
    for move in board.legal_moves:
        mate = next(mating_checks(context.child(move)), None)
        if mate is None:
            safe.append(move)
        else:
            refuted.append((move, mate))
    for move, mate in refuted:
        yield Explanation(move, "allows_mate_after_evasion",
                          ("The opponent has an immediate mate.",), ((move, mate),))
    if not refuted:
        return
    if len(safe) > 1:
        king_moves = [move for move in safe if board.piece_type_at(move.from_square) == chess.KING]
        if len(king_moves) != 1:
            return
        king_move = king_moves[0]
        losses = tuple(evasion_material_loss(context, move) for move in safe if move != king_move)
        if all(losses):
            yield Explanation(
                king_move, "king_evasion_avoids_mate_and_exchange_loss",
                ("The king can escape without allowing mate in one.",
                 "The other evasions allow mate or lose material on the evasion square."),
                lines=((king_move,), *refuted, *losses),
            )
        return
    if not safe:
        return
    move = safe[0]
    is_block = board.piece_type_at(move.from_square) != chess.KING and not board.is_capture(move)
    fact = "Interpose to answer the check." if is_block else "Answer the check with the unique safe evasion."
    yield Explanation(
        move, "avoid_mate_in_one",
        (fact, "Every other legal evasion gives the opponent an immediate mate."),
        tuple(refuted), Strength.ONLY_SAFE_EVASION,
    )


def king_evades_check_and_backs_queen_off_rook_file(context):
    board = context.board
    color = board.turn
    king = board.king(color)
    if king is None:
        return
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    queens = board.pieces_mask(chess.QUEEN, color)
    for queen in chess.scan_forward(queens):
        file = chess.BB_FILES[chess.square_file(queen)]
        attackers = board.attackers_mask(not color, queen) & enemy_rooks & file
        if not attackers:
            continue
        for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[king], to_mask=~file & chess.BB_ALL):
            if board.is_capture(move) or not chess.BB_KING_ATTACKS[move.to_square] & chess.BB_SQUARES[queen]:
                continue
            child = context.child(move)
            for take in child.generate_legal_captures(from_mask=attackers, to_mask=chess.BB_SQUARES[queen]):
                reply = chess.Move(move.to_square, queen)
                if reply in play(child, take).legal_moves:
                    yield Explanation(
                        move, "king_evades_check_and_backs_queen_off_rook_file",
                        ("The king evades check and stays off the rook's file while retaining a recapture on the queen's square.",),
                        bindings=(("king", move.to_square), ("queen", queen)),
                        lines=((move, take, reply),),
                    )


def evasion_leaves_queen_to_rook(context):
    board = context.board
    color = board.turn
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    if not enemy_rooks or not board.pieces_mask(chess.QUEEN, color):
        return
    for move in board.legal_moves:
        child = context.child(move)
        queens = child.pieces_mask(chess.QUEEN, color)
        for take in child.generate_legal_captures(from_mask=enemy_rooks, to_mask=queens):
            after = play(child, take)
            if not any(after.generate_legal_captures(to_mask=chess.BB_SQUARES[take.to_square])):
                yield Explanation(
                    move, "evasion_leaves_queen_to_rook",
                    ("The evasion leaves the queen open to a rook capture with no immediate recapture.",),
                    bindings=(("queen", take.to_square), ("opposing_rook", take.from_square)),
                    lines=((move, take),),
                )


def bishop_blocks_check_preserving_center_knight(context):
    board = context.board
    color = board.turn
    center = chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5
    pawns = board.pieces_mask(chess.PAWN, color) & center
    queens = board.pieces_mask(chess.QUEEN, color)
    if not pawns or not queens or not board.has_castling_rights(color):
        return
    for move in board.generate_legal_moves(from_mask=board.pieces_mask(chess.BISHOP, color)):
        if board.is_capture(move):
            continue
        square = chess.BB_SQUARES[move.to_square]
        alternatives = board.generate_legal_moves(from_mask=board.pieces_mask(chess.KNIGHT, color), to_mask=square)
        if not any(board.attacks_mask(knight.from_square) & pawns for knight in alternatives):
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=int(board.checkers()), to_mask=square):
            for reply in play(child, take).generate_legal_captures(from_mask=queens, to_mask=square):
                yield Explanation(
                    move, "bishop_blocks_check_preserving_center_knight",
                    ("The bishop blocks check with a queen recapture if exchanged.",
                     "The knight keeps its central pawn covered and the king retains castling rights."),
                    lines=((move, take, reply),),
                )


def paired_pawns_block_queen_bishop_mate(context):
    board = context.board
    color = board.turn
    if board.is_check():
        return
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    enemy_queens = board.pieces(chess.QUEEN, not color)
    if not pawns or not enemy_bishops or not enemy_queens:
        return
    passed = play(board, chess.Move.null())
    for queen in enemy_queens:
        for threat in mating_checks(passed, chess.BB_SQUARES[queen]):
            mated = play(passed, threat)
            support = mated.attackers_mask(not color, threat.to_square) & enemy_bishops
            if not support:
                continue
            blocks = chess.between(queen, threat.to_square)
            for move in board.generate_legal_moves(from_mask=pawns, to_mask=blocks):
                child = context.child(move)
                defenders = child.attackers_mask(color, move.to_square) & pawns
                if defenders.bit_count() >= 2 and not any(mating_checks(child)):
                    yield Explanation(
                        move, "paired_pawns_block_queen_bishop_mate",
                        ("The pawn blocks the queen's mating diagonal and two friendly pawns guard the block.",),
                        bindings=(("block", move.to_square), ("mate_destination", threat.to_square)),
                        lines=((move,),),
                    )


def queen_captures_checker_preserving_center_knight(context):
    board = context.board
    color = board.turn
    center = chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5
    pawns = board.pieces_mask(chess.PAWN, color) & center
    targets = int(board.checkers()) & board.bishops
    if not pawns or not targets or not board.has_castling_rights(color):
        return
    knights = board.pieces_mask(chess.KNIGHT, color)
    queens = board.pieces_mask(chess.QUEEN, color)
    for move in board.generate_legal_captures(from_mask=queens, to_mask=targets):
        square = chess.BB_SQUARES[move.to_square]
        if any(context.child(move).generate_legal_captures(to_mask=square)):
            continue
        for alternative in board.generate_legal_captures(from_mask=knights, to_mask=square):
            cover = (board.attacks_mask(alternative.from_square)
                     & ~chess.BB_KNIGHT_ATTACKS[move.to_square] & pawns)
            if cover:
                yield Explanation(
                    move, "queen_captures_checker_preserving_center_knight",
                    ("The queen can take the checking bishop safely while the knight keeps a central pawn covered.",
                     "The king keeps its castling rights."),
                    bindings=(("pawn", chess.lsb(cover)), ("knight", alternative.from_square)),
                    lines=((move,), (alternative,)),
                )


def king_evades_rook_check_and_guards_minor_and_pawn(context):
    board = context.board
    color = board.turn
    king = board.king(color)
    opposing_rooks = board.pieces_mask(chess.ROOK, not color)
    if king is None or not board.checkers_mask() & opposing_rooks:
        return
    pawns = board.pieces_mask(chess.PAWN, color)
    minors = (board.knights | board.bishops) & board.occupied_co[color]
    for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[king]):
        guarded = chess.BB_KING_ATTACKS[move.to_square]
        if not (guarded & pawns and guarded & minors):
            continue
        yield Explanation(
            move, "king_evades_rook_check_and_guards_minor_and_pawn",
            ("The king steps out of the rook check and guards both a pawn and a minor piece.",),
            bindings=(("king", move.to_square), ("pawn", chess.lsb(guarded & pawns)),
                      ("minor", chess.lsb(guarded & minors))),
            lines=((move,),),
        )


def knight_evades_rook_and_attacks_other_rook(context):
    board = context.board
    color = board.turn
    knights = board.pieces_mask(chess.KNIGHT, color)
    rooks = board.pieces_mask(chess.ROOK, not color)
    if rooks.bit_count() < 2:
        return
    for knight in chess.scan_forward(knights):
        attackers = board.attackers_mask(not color, knight) & rooks
        if not attackers:
            continue
        for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[knight]):
            targets = chess.BB_KNIGHT_ATTACKS[move.to_square] & rooks & ~attackers
            if not targets or board.is_capture(move):
                continue
            child = context.child(move)
            if not any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
                yield Explanation(
                    move, "knight_evades_rook_and_attacks_other_rook",
                    ("The knight escapes one rook's line and attacks the other rook.",),
                    bindings=(("knight", move.to_square), ("attacking_rook", chess.lsb(attackers)),
                              ("threatened_rook", chess.lsb(targets))),
                    lines=((move,),),
                )


def queen_evades_bishop_behind_contested_pawn(context):
    board = context.board
    color = board.turn
    queens = board.pieces(chess.QUEEN, color)
    bishops = board.pieces_mask(chess.BISHOP, not color)
    own_pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    center = chess.BB_D4 | chess.BB_D5 | chess.BB_E4 | chess.BB_E5
    for queen in queens:
        if not board.attackers_mask(not color, queen) & bishops:
            continue
        for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[queen]):
            if board.is_capture(move) or chess.square_file(queen) == chess.square_file(move.to_square):
                continue
            target = move.to_square
            file = chess.BB_FILES[chess.square_file(target)]
            if not (file & enemy_pawns and file & enemy_knights):
                continue
            child = context.child(move)
            attacks = child.attacks_mask(target)
            if not attacks & enemy_pawns & center:
                continue
            if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[target])):
                continue
            for pawn in chess.scan_forward(attacks & file & own_pawns):
                if (pawn > target) != color or not board.attackers_mask(not color, pawn) & enemy_pawns:
                    continue
                for knight in chess.scan_forward(file & enemy_knights):
                    if (knight > pawn) != color or chess.between(pawn, knight) & child.occupied:
                        continue
                    if not any((opposing_pawn > knight) == color
                               for opposing_pawn in chess.scan_forward(file & enemy_pawns)):
                        continue
                    yield Explanation(
                        move, "queen_evades_bishop_behind_contested_pawn",
                        ("The queen escapes the bishop and backs a pawn under attack on a contested file.",
                         "The queen also attacks an enemy pawn in the center."),
                        lines=((move,),),
                        bindings=(("queen", target), ("supported_pawn", pawn), ("opposing_knight", knight)),
                    )


def queen_evades_bishop_beside_king_and_guards_knight(context):
    board = context.board
    color = board.turn
    king = board.king(color)
    if king is None or not board.has_castling_rights(color):
        return
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    for queen in board.pieces(chess.QUEEN, color):
        attackers = board.attackers_mask(not color, queen) & enemy_bishops
        if not attackers:
            continue
        file = chess.BB_FILES[chess.square_file(queen)]
        nearby = chess.BB_KING_ATTACKS[king] & file
        for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[queen], to_mask=nearby):
            if board.is_capture(move):
                continue
            child = context.child(move)
            for take in child.generate_legal_captures(from_mask=attackers, to_mask=knights):
                reply = chess.Move(move.to_square, take.to_square)
                if play(child, take).is_legal(reply):
                    yield Explanation(
                        move, "queen_evades_bishop_beside_king_and_guards_knight",
                        ("The queen retreats beside the king and can recapture if the bishop takes the knight on the opened diagonal.",),
                        bindings=(("knight", reply.to_square), ("queen", move.to_square)),
                        lines=((move, take, reply),),
                    )


def queen_takes_checking_rook_to_keep_rook_on_pawn_file(context):
    board = context.board
    color = board.turn
    queens = board.pieces_mask(chess.QUEEN, color)
    rooks = board.pieces_mask(chess.ROOK, color)
    targets = int(board.checkers()) & board.rooks
    enemy_rooks = board.pieces_mask(chess.ROOK, not color) & ~targets
    pawns = board.pieces_mask(chess.PAWN, color)
    for move in board.generate_legal_captures(from_mask=queens, to_mask=targets):
        if any(context.child(move).generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
            continue
        for other in board.generate_legal_captures(from_mask=rooks, to_mask=chess.BB_SQUARES[move.to_square]):
            file = chess.BB_FILES[chess.square_file(other.from_square)]
            guarded = board.attacks_mask(other.from_square) & pawns & file
            alternative = context.child(other)
            for take in alternative.generate_legal_captures(from_mask=enemy_rooks & file, to_mask=guarded):
                child = context.child(move)
                if child.is_legal(take) and play(child, take).is_legal(chess.Move(other.from_square, take.to_square)):
                    yield Explanation(
                        move, "queen_takes_checking_rook_to_keep_rook_on_pawn_file",
                        ("The queen can take the checking rook and keep the friendly rook defending a pawn on the other file.",),
                        bindings=(("rook", other.from_square), ("pawn", take.to_square)),
                        lines=((move, take, chess.Move(other.from_square, take.to_square)), (other, take)),
                    )


def bishop_evades_rook_under_queen_and_pawn_cover(context):
    board = context.board
    color = board.turn
    bishops = board.pieces_mask(chess.BISHOP, color)
    queens = board.pieces_mask(chess.QUEEN, color)
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    for move in board.generate_legal_moves(from_mask=bishops):
        source, target = move.from_square, move.to_square
        if board.is_capture(move) or not board.attackers_mask(not color, source) & enemy_rooks:
            continue
        child = context.child(move)
        landing = chess.BB_SQUARES[target]
        for take in child.generate_legal_captures(from_mask=enemy_rooks, to_mask=landing):
            replies = tuple(play(child, take).generate_legal_captures(to_mask=landing))
            recapturers = chess.SquareSet(reply.from_square for reply in replies)
            if recapturers & queens and recapturers & pawns:
                yield Explanation(
                    move, "bishop_evades_rook_under_queen_and_pawn_cover",
                    ("The bishop leaves the rook's attack. If the other rook takes, the queen or a pawn can recapture.",),
                    bindings=(("bishop", target), ("opposing_rook", take.from_square)),
                    lines=tuple((move, take, reply) for reply in replies
                                if chess.BB_SQUARES[reply.from_square] & (queens | pawns)),
                )


def queen_evades_pawn_and_keeps_knight_under_attack(context):
    board = context.board
    color = board.turn
    queens = board.pieces(chess.QUEEN, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    central_pawns = enemy_pawns & (chess.BB_FILE_D | chess.BB_FILE_E)
    for queen in queens:
        if not board.attackers_mask(not color, queen) & enemy_pawns:
            continue
        contested = chess.SquareSet(knight for knight in board.attacks(queen) & enemy_knights
                                    if board.attackers_mask(color, knight) & bishops)
        if not contested:
            continue
        for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[queen]):
            if board.is_capture(move):
                continue
            child = context.child(move)
            targets = child.attacks(move.to_square)
            retained = targets & contested
            if not (retained and targets & central_pawns):
                continue
            if not any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
                yield Explanation(
                    move, "queen_evades_pawn_and_keeps_knight_under_attack",
                    ("The queen escapes the pawn and keeps attacking the knight alongside its bishop.",
                     "It also attacks a central pawn from the new square."),
                    bindings=(("queen", move.to_square), ("knight", min(retained))),
                    lines=((move,),),
                )


def king_steps_off_queen_file_to_guard_pawn(context):
    board = context.board
    color = board.turn
    king = board.king(color)
    home_rank = chess.BB_RANK_1 if color else chess.BB_RANK_8
    if king is None or not chess.BB_SQUARES[king] & home_rank or not board.has_kingside_castling_rights(color):
        return
    for queen in board.pieces(chess.QUEEN, not color):
        for pawn in queen_targets_pawn_in_front_of_corner_rook(board, queen, not color):
            if board.attackers_mask(color, pawn):
                continue
            for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[king], to_mask=home_rank):
                landing = move.to_square
                if not chess.BB_KING_ATTACKS[landing] & chess.BB_SQUARES[pawn]:
                    continue
                if board.is_castling(move) or chess.square_file(landing) == chess.square_file(queen):
                    continue
                child = context.child(move)
                take = chess.Move(queen, pawn)
                if take not in child.legal_moves:
                    continue
                take_back = chess.Move(landing, pawn)
                if take_back in play(child, take).legal_moves:
                    yield Explanation(
                        move, "king_steps_off_queen_file_to_guard_pawn",
                        ("The king covers the attacked pawn while staying off the opposing queen's file.",),
                        bindings=(("king", landing), ("shelter_pawn", pawn)),
                        lines=((move, take, take_back),),
                    )


def queen_leaves_rook_file_and_joins_knight_pressure(context):
    board = context.board
    color = board.turn
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    edge = chess.BB_FILE_A | chess.BB_FILE_H
    if not all((enemy_rooks, enemy_pawns & edge, knights)):
        return
    for queen in board.pieces(chess.QUEEN, color):
        file = chess.BB_FILES[chess.square_file(queen)]
        if not board.attackers_mask(not color, queen) & enemy_rooks & file:
            continue
        for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[queen], to_mask=~file & chess.BB_ALL):
            if board.is_capture(move):
                continue
            child = context.child(move)
            attacks = child.attacks_mask(move.to_square)
            if not (attacks & knights and attacks & enemy_pawns & edge):
                continue
            if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
                continue
            for knight in chess.scan_forward(attacks & knights):
                pawns = attacks & enemy_pawns & edge & chess.BB_KNIGHT_ATTACKS[knight]
                if pawns:
                    yield Explanation(
                        move, "queen_leaves_rook_file_and_joins_knight_pressure",
                        ("The queen escapes the rook's file, keeps the knight defended and joins its attack on an edge pawn.",),
                        bindings=(("queen", move.to_square), ("knight", knight), ("target_pawn", chess.lsb(pawns))),
                        lines=((move,),),
                    )


def queen_evades_bishop_and_pins_pawn_to_king(context):
    board = context.board
    color = board.turn
    queens = board.pieces(chess.QUEEN, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    central = chess.BB_FILE_D | chess.BB_FILE_E
    enemy_pawns = board.pieces_mask(chess.PAWN, not color) & central
    king = board.king(not color)
    if king is None:
        return
    for queen in queens:
        if not board.attackers_mask(not color, queen) & enemy_bishops:
            continue
        for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[queen]):
            if board.is_capture(move):
                continue
            child = context.child(move)
            if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
                continue
            screen = chess.between(move.to_square, king) & child.occupied
            if screen.bit_count() == 1 and screen & enemy_pawns and screen & child.attacks_mask(move.to_square):
                yield Explanation(
                    move, "queen_evades_bishop_and_pins_pawn_to_king",
                    ("The queen leaves the bishop's attack and pins a central pawn to its king.",),
                    bindings=(("queen", move.to_square), ("pinned_pawn", chess.lsb(screen))),
                    lines=((move,),),
                )


def rook_backed_knight_screens_queen_exchange(context):
    board = context.board
    color = board.turn
    queens = board.pieces_mask(chess.QUEEN, color)
    enemy_queens = board.pieces_mask(chess.QUEEN, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    rooks = board.pieces_mask(chess.ROOK, color)
    if not all((queens, enemy_queens, knights, enemy_knights, rooks)):
        return
    for exchange in board.generate_legal_captures(from_mask=queens, to_mask=enemy_queens):
        screen = chess.between(exchange.from_square, exchange.to_square)
        if not screen:
            continue
        recapture = next(context.child(exchange).generate_legal_captures(
            from_mask=enemy_knights, to_mask=chess.BB_SQUARES[exchange.to_square]), None)
        if recapture is None:
            continue
        for move in board.generate_legal_moves(from_mask=knights, to_mask=screen):
            child = context.child(move)
            take = chess.Move(exchange.to_square, move.to_square)
            if take not in child.legal_moves:
                continue
            rook_reply = next(play(child, take).generate_legal_captures(
                from_mask=rooks, to_mask=chess.BB_SQUARES[move.to_square]), None)
            if rook_reply:
                yield Explanation(
                    move, "rook_backed_knight_screens_queen_exchange",
                    ("The knight screens the two queens and a rook can recapture if the queen takes it.",
                     "Taking with the queen instead would bring the opposing knight to the exchange square."),
                    bindings=(("knight", move.to_square), ("rook", rook_reply.from_square)),
                    lines=((move, take, rook_reply), (exchange, recapture)),
                )


def rook_lifts_to_guard_pawn_attacked_by_knight(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    rooks = board.pieces_mask(chess.ROOK, color)
    knights = board.pieces_mask(chess.KNIGHT, not color)
    forward = 8 if color else -8
    if not knights or pawns.bit_count() < 3:
        return
    for move in board.generate_legal_moves(from_mask=rooks):
        source, target = move.from_square, move.to_square
        if chess.square_file(source) != chess.square_file(target) or (target - source) * forward <= 0:
            continue
        ahead = target + forward
        if not 0 <= ahead < 64 or not pawns & chess.BB_SQUARES[ahead]:
            continue
        side_pawns = pawns & chess.BB_KING_ATTACKS[target] & chess.BB_RANKS[chess.square_rank(target)]
        if side_pawns.bit_count() != 2:
            continue
        undefended = chess.SquareSet(pawn for pawn in chess.scan_forward(side_pawns)
                                    if not board.attackers_mask(color, pawn))
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=knights, to_mask=int(undefended)):
            reply = chess.Move(target, take.to_square)
            if reply in play(child, take).legal_moves:
                yield Explanation(
                    move, "rook_lifts_to_guard_pawn_attacked_by_knight",
                    ("The rook guards the attacked pawn from the side while staying behind its own file's pawn.",),
                    bindings=(("rook", target), ("pawn", take.to_square), ("attacking_knight", take.from_square)),
                    lines=((move, take, reply),),
                )


def rook_lifts_to_cover_knight_on_screened_file(context):
    board = context.board
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color)
    pawns = board.pieces_mask(chess.PAWN, color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    if not all((rooks, pawns, knights, enemy_rooks, enemy_knights)):
        return
    forward = 8 if color else -8
    for move in board.generate_legal_moves(from_mask=rooks):
        source, landing = move.from_square, move.to_square
        if landing - source != forward or board.is_capture(move):
            continue
        child = context.child(move)
        line = child.attacks_mask(landing)
        if not (line & pawns & chess.BB_FILES[chess.square_file(landing)]):
            continue
        for knight in chess.scan_forward(line & knights & chess.BB_RANKS[chess.square_rank(landing)]):
            file = chess.BB_FILES[chess.square_file(knight)]
            for rook in chess.scan_forward(enemy_rooks & file):
                screen = chess.between(rook, knight) & board.occupied
                if screen.bit_count() != 1 or not screen & pawns:
                    continue
                pawn = chess.lsb(screen)
                if not board.attackers_mask(not color, pawn) & enemy_knights:
                    continue
                if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[landing])):
                    continue
                yield Explanation(
                    move, "rook_lifts_to_cover_knight_on_screened_file",
                    ("The rook stays behind its pawn and covers the knight behind the contested pawn screen.",),
                    bindings=(("rook", landing), ("knight", knight), ("screen", pawn), ("opposing_rook", rook)),
                    lines=((move,),),
                )
                for exchange in child.generate_legal_captures(from_mask=enemy_knights, to_mask=bishops):
                    after_exchange = play(child, exchange)
                    recapture = chess.Move(pawn, exchange.to_square)
                    if recapture not in after_exchange.legal_moves:
                        continue
                    rook_capture = chess.Move(rook, knight)
                    if rook_capture in play(after_exchange, recapture).legal_moves:
                        yield Explanation(
                            move, "rook_covers_knight_before_bishop_exchange_opens_file",
                            ("The rook adds a defender to a knight that would come under attack if the pawn "
                             "left its file to recapture after a bishop exchange.",),
                            lines=((move, exchange, recapture, rook_capture),),
                        )


def rook_retreats_from_bishop_along_contested_file(context):
    board = context.board
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color)
    bishops = board.pieces_mask(chess.BISHOP, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    pawns = board.pieces_mask(chess.PAWN, not color)
    if rooks.bit_count() < 2 or not all((bishops, knights, pawns)) or board.is_check():
        return
    attacks = {rook: [] for rook in chess.scan_forward(rooks)
               if board.attackers_mask(not color, rook) & bishops}
    opponent = board.copy(stack=False)
    opponent.turn = not color
    opponent.ep_square = None
    for threat in opponent.generate_legal_moves(from_mask=bishops):
        if not opponent.is_capture(threat):
            for rook in play(opponent, threat).attacks(threat.to_square) & rooks:
                attacks.setdefault(rook, []).append(threat)
    for source, threats in attacks.items():
        file = chess.BB_FILES[chess.square_file(source)]
        retreats = sorted(board.generate_legal_moves(from_mask=chess.BB_SQUARES[source], to_mask=file),
                          key=lambda move: move.to_square, reverse=not color)
        for move in retreats:
            landing = move.to_square
            if (landing > source) == color or board.is_capture(move):
                continue
            child = context.child(move)
            backing = child.attackers_mask(color, landing) & rooks & ~chess.BB_SQUARES[source]
            landing_mask = chess.BB_SQUARES[landing]
            if not backing or any(child.generate_legal_captures(to_mask=landing_mask)):
                continue
            if any(threat in child.legal_moves and play(child, threat).attacks_mask(threat.to_square) & landing_mask
                   for threat in threats):
                continue
            targets = child.attacks_mask(landing) & file & pawns
            pawn = next((pawn for pawn in chess.scan_forward(targets)
                         if child.attackers_mask(color, pawn) & knights), None)
            if pawn is not None:
                yield Explanation(
                    move, "rook_retreats_from_bishop_along_contested_file",
                    ("The rook steps out of the bishop's reach or preempts its attack.",
                     "The other rook covers the retreat and pressure remains on the pawn attacked by the knight."),
                    bindings=(("rook", landing), ("supporting_rook", chess.lsb(backing)), ("pawn", pawn)),
                    lines=((move,),),
                )
                break
