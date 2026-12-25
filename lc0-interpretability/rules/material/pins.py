"""Pins."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, bishop_pins_knight_to_king, moves_by
from ..registry import rule


def rook_pins_bishop_to_king(board, color):
    king = board.king(color)
    if king is None:
        return
    file = chess.BB_FILES[chess.square_file(king)]
    rooks = board.pieces_mask(chess.ROOK, not color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    for rook in chess.scan_forward(rooks & file):
        screen = chess.between(rook, king) & board.occupied
        if screen and screen.bit_count() == 1 and screen & bishops:
            yield rook, chess.lsb(screen)


@rule()
def exchanges_around_rook_pinned_bishop(context):
    board = context.board
    color = board.turn
    own_pawns = board.pieces_mask(chess.PAWN, color)
    own_bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    queens = board.pieces_mask(chess.QUEEN, color)
    for rook, pinned in rook_pins_bishop_to_king(board, color):
        for move in board.generate_legal_captures(from_mask=own_pawns, to_mask=enemy_bishops):
            for other in board.generate_legal_captures(from_mask=queens, to_mask=chess.BB_SQUARES[move.to_square]):
                if (board.attackers_mask(color, pinned) & chess.BB_SQUARES[other.from_square]
                        and not context.child(other).attackers_mask(color, pinned) & chess.BB_SQUARES[other.to_square]
                        and not context.captures_on_landing(move)):
                    yield Explanation(
                        move, "pawn_recaptures_keeping_queen_cover_of_pinned_bishop",
                        ("The pawn recaptures and keeps the queen guarding the bishop pinned by the rook.",),
                        bindings=(("pinned_bishop", pinned), ("opposing_rook", rook)),
                        lines=((move,), (other,)),
                    )

    enemy_queens = board.pieces_mask(chess.QUEEN, not color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    for rook, pinned in rook_pins_bishop_to_king(board, not color):
        guards = board.attackers_mask(not color, pinned) & enemy_queens
        for move in board.generate_legal_captures(from_mask=own_bishops, to_mask=enemy_knights):
            child = context.child(move)
            for take in child.generate_legal_captures(from_mask=guards, to_mask=chess.BB_SQUARES[move.to_square]):
                replied = play(child, take)
                if not replied.attackers_mask(not color, pinned) & chess.BB_SQUARES[take.to_square]:
                    yield Explanation(
                        move, "bishop_takes_knight_to_deflect_guard_of_pinned_bishop",
                        ("Taking the knight offers a queen recapture that would pull it away from the pinned bishop.",),
                        bindings=(("pinned_bishop", pinned), ("rook", rook)),
                        lines=((move, take),),
                    )
        for move in board.generate_legal_moves(from_mask=own_bishops):
            if board.is_capture(move) or board.attacks_mask(move.from_square) & chess.BB_SQUARES[pinned]:
                continue
            child = context.child(move)
            if not child.attacks_mask(move.to_square) & chess.BB_SQUARES[pinned]:
                continue
            if context.captures_on_landing(move):
                continue
            blocks = chess.between(move.to_square, pinned)
            if any(chess.BB_PAWN_ATTACKS[not color][block.to_square] & chess.BB_SQUARES[move.to_square]
                   for block in child.generate_legal_moves(from_mask=child.pieces_mask(chess.PAWN, not color),
                                                           to_mask=blocks)):
                continue
            yield Explanation(
                move, "bishop_adds_attack_to_rook_pinned_bishop",
                ("The bishop adds a second attack to the opposing bishop that the rook pins to its king.",),
                bindings=(("pinned_bishop", pinned), ("rook", rook)),
                lines=((move,),),
            )


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_pins_knight_pressuring_center_to_rook(context, moves):
    board = context.board
    color = board.turn
    central_pawns = board.pieces_mask(chess.PAWN, color) & CENTER
    knights = chess.SquareSet(knight for knight in board.pieces(chess.KNIGHT, not color)
                             if chess.BB_KNIGHT_ATTACKS[knight] & central_pawns)
    rooks = board.pieces_mask(chess.ROOK, not color)
    if not knights or not rooks:
        return
    for move in moves:
        child = context.child(move)
        attacked_knights = child.attacks(move.to_square) & knights
        if attacked_knights and exchange_on(child, move.to_square)[0]:
            continue
        for knight in attacked_knights:
            for rook in chess.scan_forward(rooks):
                between = chess.between(move.to_square, rook)
                knight_bit = chess.BB_SQUARES[knight]
                if between & child.occupied == knight_bit:
                    yield Explanation(
                        move, "bishop_pins_knight_pressuring_center_to_rook",
                        ("The bishop attacks a knight that stands alone between it and a rook.",
                         "The knight also attacks a friendly central pawn."),
                        bindings=(("bishop", move.to_square), ("knight", knight), ("rook", rook),
                                  ("central_pawn", chess.lsb(chess.BB_KNIGHT_ATTACKS[knight] & central_pawns))),
                        lines=((move,),),
                    )


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_pins_knight_defending_attacked_pawn(context, moves):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color) & CENTER
    enemy_pawns = board.pieces_mask(chess.PAWN, not color) & CENTER
    knights = board.pieces_mask(chess.KNIGHT, not color)
    if not all((pawns, enemy_pawns, knights)):
        return
    contested = chess.SquareSet(pawn for pawn in chess.scan_forward(enemy_pawns)
                               if board.attackers_mask(color, pawn) & pawns)
    if not contested:
        return
    for move in moves:
        child = context.child(move)
        for knight in chess.scan_forward(child.attacks_mask(move.to_square) & knights):
            defended = contested & chess.BB_KNIGHT_ATTACKS[knight]
            if defended and bishop_pins_knight_to_king(child, not color, move.to_square, knight):
                yield Explanation(
                    move, "bishop_pins_knight_defending_attacked_pawn",
                    ("The bishop pins a knight to its king and removes its defense of an attacked central pawn.",),
                    bindings=(("bishop", move.to_square), ("knight", knight), ("contested_pawn", min(defended))),
                    lines=((move,),),
                )


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT))
def attacked_bishop_takes_pinned_knight_with_check(context, moves):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, not color)
    edge = chess.BB_FILE_A | chess.BB_FILE_H
    for move in moves:
        source, target = move.from_square, move.to_square
        if (move not in context.checking_moves or not board.attackers_mask(not color, source) & pawns & edge
                or not bishop_pins_knight_to_king(board, not color, source, target)):
            continue
        yield Explanation(
            move, "attacked_bishop_takes_pinned_knight_with_check",
            ("The bishop under pawn attack can take the pinned knight with check.",),
            bindings=(("bishop", source), ("knight", target)),
            lines=((move,),),
        )
