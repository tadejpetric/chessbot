"""Queen escapes."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule()
def queen_evades_bishop_behind_contested_pawn(context):
    board = context.board
    color = board.turn
    queens = board.pieces(chess.QUEEN, color)
    bishops = board.pieces_mask(chess.BISHOP, not color)
    own_pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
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
            if not attacks & enemy_pawns & CENTER:
                continue
            if context.captures_on_landing(move):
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


@rule()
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


@rule()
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
            if not context.captures_on_landing(move):
                yield Explanation(
                    move, "queen_evades_pawn_and_keeps_knight_under_attack",
                    ("The queen escapes the pawn and keeps attacking the knight alongside its bishop.",
                     "It also attacks a central pawn from the new square."),
                    bindings=(("queen", move.to_square), ("knight", min(retained))),
                    lines=((move,),),
                )


@rule()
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
            if context.captures_on_landing(move):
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


@rule()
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
            if context.captures_on_landing(move):
                continue
            screen = chess.between(move.to_square, king) & child.occupied
            if screen.bit_count() == 1 and screen & enemy_pawns and screen & child.attacks_mask(move.to_square):
                yield Explanation(
                    move, "queen_evades_bishop_and_pins_pawn_to_king",
                    ("The queen leaves the bishop's attack and pins a central pawn to its king.",),
                    bindings=(("queen", move.to_square), ("pinned_pawn", chess.lsb(screen))),
                    lines=((move,),),
                )


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_retreat_targets_advanced_pawn(context, moves):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    pawns = board.pieces_mask(chess.PAWN, not us) & third
    for move in moves:
        if not board.attackers_mask(not us, move.from_square) & board.bishops:
            continue
        targets = context.child(move).attacks_mask(move.to_square) & pawns
        if targets and not targets & chess.BB_RANKS[chess.square_rank(move.to_square)]:
            if (chess.square_file(move.to_square) == chess.square_file(move.from_square)
                    and not context.captures_on_landing(move)):
                yield Explanation(move, "queen_escapes_up_file_attacking_advanced_pawn",
                                  ("The queen escapes a bishop along its file and attacks an advanced pawn.",),
                                  bindings=(("pawn", chess.lsb(targets)),))
