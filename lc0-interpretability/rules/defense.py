"""Consequences of legal check evasions."""

import chess

from .core import Explanation, Strength
from .geometry import mating_checks, play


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
    if len(safe) != 1 or not refuted:
        return
    move = safe[0]
    is_block = board.piece_type_at(move.from_square) != chess.KING and not board.is_capture(move)
    fact = "Interpose to answer the check." if is_block else "Answer the check with the unique safe evasion."
    yield Explanation(
        move, "avoid_mate_in_one",
        (fact, "Every other legal evasion gives the opponent an immediate mate."),
        tuple(refuted), Strength.ONLY_SAFE_EVASION,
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
