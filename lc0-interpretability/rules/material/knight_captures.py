"""Knight captures."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, target=chess.PAWN))
def knight_capture_unblocks_rook_support(context, moves):
    board = context.board
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    if not rooks or not bishops:
        return
    for capture in moves:
        source_file = chess.BB_FILES[chess.square_file(capture.from_square)]
        for rook in chess.scan_forward(rooks & source_file):
            if capture.from_square not in board.attacks(rook):
                continue
            child = context.child(capture)
            newly_defended = child.attacks(rook) - board.attacks(rook)
            for bishop in newly_defended & bishops & source_file:
                yield Explanation(
                    capture, "knight_capture_unblocks_rook_support",
                    ("The knight takes a pawn and opens its rook's line of support to a bishop.",),
                    bindings=(("knight", capture.to_square), ("rook", rook), ("bishop", bishop)),
                    lines=((capture,),),
                )


@rule(moves=moves_by(chess.KNIGHT, target=chess.PAWN))
def knight_takes_pawn_with_tempo_against_rook(context, moves):
    board = context.board
    color = board.turn
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    for move in moves:
        threatened = chess.BB_KNIGHT_ATTACKS[move.to_square] & enemy_rooks
        if not threatened:
            continue
        if not context.captures_on_landing(move):
            yield Explanation(
                move, "knight_takes_pawn_with_tempo_against_rook",
                ("The knight wins the pawn and attacks an opposing rook.",),
                bindings=(("knight", move.to_square), ("opposing_rook", chess.lsb(threatened))),
                lines=((move,),),
            )


def pawn_captures_opening_rook_attack(board, target):
    color = board.turn
    own_pawns = board.pieces_mask(chess.PAWN, color)
    own_knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    for move in board.generate_legal_captures(from_mask=own_pawns, to_mask=target):
        source_file = chess.BB_FILES[chess.square_file(move.from_square)]
        if not (enemy_rooks & source_file and own_knights & source_file):
            continue
        child = play(board, move)
        for take in child.generate_legal_captures(from_mask=enemy_rooks & source_file,
                                                 to_mask=own_knights & source_file):
            if not chess.between(take.from_square, take.to_square) & chess.BB_SQUARES[move.from_square]:
                continue
            if not any(play(child, take).generate_legal_captures(to_mask=chess.BB_SQUARES[take.to_square])):
                yield move, take


@rule(moves=moves_by(chess.KNIGHT, target=chess.BISHOP))
def knight_exchange_exploits_pawn_screen(context, moves):
    for move in moves:
        target = chess.BB_SQUARES[move.to_square]
        for reply, take in pawn_captures_opening_rook_attack(context.child(move), target):
            yield Explanation(
                move, "knight_exchange_exploits_pawn_screen",
                ("The knight can take the bishop. If a pawn recaptures, a rook wins the knight behind it.",),
                bindings=(("opening_pawn", reply.from_square), ("rook_target", take.to_square)),
                lines=((move, reply, take),),
            )


@rule()
def knight_recaptures_without_opening_rook_line(context):
    board = context.board
    enemy_knights = board.pieces_mask(chess.KNIGHT, not board.turn)
    for alternative, take in pawn_captures_opening_rook_attack(board, enemy_knights):
        move = chess.Move(take.to_square, alternative.to_square)
        if move not in board.legal_moves:
            continue
        yield Explanation(
            move, "knight_recaptures_without_opening_rook_line",
            ("The knight can capture and keep the pawn on its file.",
             "Taking with the pawn would expose the knight to a rook capture."),
            bindings=(("knight", move.from_square), ("screen", alternative.from_square), ("rook", take.from_square)),
            lines=((move,), (alternative, take)),
        )
        yield Explanation(
            alternative, "pawn_capture_exposes_knight_to_rook",
            ("The pawn opens the rook's line to a knight that can capture on the same square itself.",),
            lines=((alternative, take), (move,)),
        )


@rule(moves=moves_by(chess.KNIGHT, target=chess.PAWN))
def knight_removes_pawn_defending_rook_target(context, moves):
    board = context.board
    color = board.turn
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    rooks = board.pieces_mask(chess.ROOK, color)
    for move in moves:
        guarded = chess.BB_PAWN_ATTACKS[not color][move.to_square] & enemy_knights
        if not guarded:
            continue
        child = context.child(move)
        for reply in child.generate_legal_captures(
                from_mask=enemy_knights & ~guarded, to_mask=chess.BB_SQUARES[move.to_square]):
            after_reply = play(child, reply)
            for take in after_reply.generate_legal_captures(from_mask=rooks, to_mask=guarded):
                capture_square = chess.BB_SQUARES[take.to_square]
                if not any(play(after_reply, take).generate_legal_captures(to_mask=capture_square)):
                    yield Explanation(
                        move, "knight_removes_pawn_defending_rook_target",
                        ("The knight removes the pawn defending a rook target.",
                         "If the other knight recaptures, the rook wins the newly undefended knight."),
                        bindings=(("pawn", move.to_square), ("rook_target", take.to_square)),
                        lines=((move, reply, take),),
                    )


@rule(moves=moves_by(chess.KNIGHT, target=chess.KNIGHT))
def knight_captures_knight_forking_rook(context, moves):
    board = context.board
    color = board.turn
    knights = board.pieces_mask(chess.KNIGHT, color)
    rooks = board.pieces_mask(chess.ROOK, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    for move in moves:
        attacks = chess.BB_KNIGHT_ATTACKS[move.to_square]
        if not (attacks & chess.BB_SQUARES[move.from_square] and attacks & rooks):
            continue
        child = context.child(move)
        others = knights & ~chess.BB_SQUARES[move.from_square]
        for reply in child.generate_legal_captures(
                from_mask=enemy_rooks, to_mask=others | chess.BB_SQUARES[move.to_square]):
            yield Explanation(
                move, "knight_captures_knight_forking_rook",
                ("The knight removes the fork on itself and its rook. The opposing rook can still take a knight.",),
                bindings=(("forking_knight", move.to_square), ("threatened_rook", chess.lsb(attacks & rooks))),
                lines=((move, reply),),
            )


@rule(moves=moves_by(chess.KNIGHT, target=chess.BISHOP))
def exchange_attacked_knight_with_tempo(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        attackers = board.attackers_mask(not us, start)
        queens = chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.QUEEN, not us)
        if not attackers or not queens:
            continue
        for back in context.captures_on_landing(move):
            if board.piece_type_at(back.from_square) == chess.PAWN:
                yield Explanation(move, "attacked_knight_trades_bishop_with_tempo_on_queen",
                                  ("The knight under attack takes a bishop with an attack on the queen."
                                   " A pawn can recapture.",),
                                  bindings=(("attacker", chess.lsb(attackers)), ("queen", chess.lsb(queens))),
                                  lines=((move, back),))


@rule(moves=moves_by(chess.KNIGHT, target=chess.BISHOP))
def deflect_queen_from_other_knight(context, moves):
    board = context.board
    us = board.turn
    knights = board.pieces_mask(chess.KNIGHT, us)
    if knights.bit_count() < 2:
        return
    for move in moves:
        child = context.child(move)
        for reply in context.captures_on_landing(move):
            if board.piece_type_at(reply.from_square) != chess.QUEEN:
                continue
            after = play(child, reply)
            relieved = (board.attacks_mask(reply.from_square) & knights & after.knights
                        & ~after.attacks_mask(reply.to_square))
            if not relieved:
                continue
            # A checking capture elsewhere can bypass the offered exchange.
            if any(child.gives_check(take) for take in child.generate_legal_captures()
                   if take.to_square != move.to_square):
                continue
            yield Explanation(move, "knight_takes_bishop_drawing_queen_off_second_knight",
                              ("Trading the knight for a bishop draws the recapturing queen"
                               " away from the other knight.",),
                              bindings=(("knight", chess.lsb(relieved)),), lines=((move, reply),))
