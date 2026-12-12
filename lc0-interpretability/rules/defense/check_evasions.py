"""Check evasions."""

import chess

from ..core import Explanation, Strength
from ..geometry import mating_checks, play
from ..queries import CENTER, in_check
from ..registry import rule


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
@rule(when=in_check)
def only_safe_evasion(context):
    board = context.board
    safe, refuted = [], []
    for move in context.legal_moves:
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


@rule(when=in_check)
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


@rule(when=in_check)
def evasion_leaves_queen_to_rook(context):
    board = context.board
    color = board.turn
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    if not enemy_rooks or not board.pieces_mask(chess.QUEEN, color):
        return
    for move in context.legal_moves:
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


@rule(when=in_check)
def bishop_blocks_check_preserving_center_knight(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color) & CENTER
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


@rule(when=in_check)
def queen_captures_checker_preserving_center_knight(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color) & CENTER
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


@rule(when=in_check)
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


@rule(when=in_check)
def queen_takes_checking_rook_to_keep_rook_on_pawn_file(context):
    board = context.board
    color = board.turn
    queens = board.pieces_mask(chess.QUEEN, color)
    rooks = board.pieces_mask(chess.ROOK, color)
    targets = int(board.checkers()) & board.rooks
    enemy_rooks = board.pieces_mask(chess.ROOK, not color) & ~targets
    pawns = board.pieces_mask(chess.PAWN, color)
    for move in board.generate_legal_captures(from_mask=queens, to_mask=targets):
        if context.captures_on_landing(move):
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


@rule(when=in_check)
def king_returns_behind_pawns(context):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    for move in context.moves_by_piece.get(chess.KING, ()):
        if not chess.BB_SQUARES[move.to_square] & home:
            continue
        cover = chess.BB_KING_ATTACKS[move.to_square] & board.pieces_mask(chess.PAWN, us)
        if chess.popcount(cover) >= 2 and context.child(move).attackers_mask(us, move.to_square) & board.rooks:
            yield Explanation(move, "king_evades_to_rook_and_pawn_cover",
                              ("The king evades check on a rook-guarded home square behind two or more pawns.",),
                              lines=((move,),))
