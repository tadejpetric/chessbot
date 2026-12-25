"""Knight pressure."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, capture=False, to_mask=EDGE_FILES))
def flank_knight_threatens_undefended_pawn(context, moves):
    board = context.board
    color = board.turn
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    for move in moves:
        square = move.to_square
        threats = chess.BB_KNIGHT_ATTACKS[square] & enemy_pawns & ~board.attacks_mask(move.from_square)
        if not threats:
            continue
        child = context.child(move)
        if context.captures_on_landing(move):
            continue
        for pawn in chess.scan_forward(threats):
            if not child.attackers_mask(not color, pawn):
                # Attacking an unguarded pawn is very different if it can
                # safely advance with tempo against this knight.
                chase = chess.Move(pawn, pawn + (-8 if color else 8))
                if (child.is_legal(chase) and chess.BB_PAWN_ATTACKS[not color][chase.to_square] & chess.BB_SQUARES[square]
                        and not exchange_on(play(child, chase), chase.to_square)[0]):
                    continue
                yield Explanation(
                    move, "flank_knight_threatens_undefended_pawn",
                    ("The knight reaches the edge safely and attacks an undefended pawn.",),
                    bindings=(("knight", square), ("pawn", pawn)),
                    lines=((move,),),
                )


@rule()
def knight_blocks_pawn_and_covers_rook(context):
    board = context.board
    color = board.turn
    forward = 8 if color else -8
    center = (chess.BB_D4 | chess.BB_E4) if color else (chess.BB_D5 | chess.BB_E5)
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    rooks = board.pieces_mask(chess.ROOK, color)
    for move in board.generate_legal_moves(from_mask=knights, to_mask=center):
        landing = move.to_square
        blocked = landing + forward
        covered = chess.BB_KNIGHT_ATTACKS[landing] & rooks & ~board.attacks_mask(move.from_square)
        if board.is_capture(move) or not covered or not enemy_pawns & chess.BB_SQUARES[blocked]:
            continue
        child = context.child(move)
        support = child.attackers_mask(color, landing) & pawns
        if not support:
            continue
        yield Explanation(
            move, "knight_blocks_pawn_and_covers_rook",
            ("The knight takes a pawn-supported central square, blocks an opposing pawn and guards a rook.",),
            bindings=(("knight", landing), ("rook", chess.lsb(covered)), ("blocked_pawn", blocked)),
            lines=((move,),),
        )


@rule()
def knight_joins_rook_attack_on_bishop(context):
    board = context.board
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    bishops = board.pieces_mask(chess.BISHOP, not color)
    if rooks.bit_count() < 2 or not bishops:
        return
    for bishop in chess.scan_forward(bishops):
        for rook in chess.scan_forward(board.attackers_mask(color, bishop) & rooks):
            file = chess.BB_FILES[chess.square_file(rook)]
            backing = board.attackers_mask(color, rook) & rooks & file
            if not backing:
                continue
            for move in board.generate_legal_moves(from_mask=knights, to_mask=chess.BB_KNIGHT_ATTACKS[bishop]):
                if board.is_capture(move):
                    continue
                child = context.child(move)
                if not child.attackers_mask(color, rook) & backing:
                    continue
                if context.captures_on_landing(move):
                    continue
                yield Explanation(
                    move, "knight_joins_rook_attack_on_bishop",
                    ("The knight joins the front rook's attack on a bishop and keeps the two rooks connected.",),
                    bindings=(("knight", move.to_square), ("bishop", bishop), ("attacking_rook", rook)),
                    lines=((move,),),
                )


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def queen_backs_knight_attacking_multiple_targets(context, moves):
    board = context.board
    color = board.turn
    knights = board.pieces_mask(chess.KNIGHT, color)
    queens = board.pieces_mask(chess.QUEEN, color)
    bishops = board.pieces_mask(chess.BISHOP, not color)
    pawn_files = chess.BB_FILE_A | chess.BB_FILE_D | chess.BB_FILE_E | chess.BB_FILE_H
    pawns = board.pieces_mask(chess.PAWN, not color) & pawn_files
    if not all((knights, queens, pawns)):
        return
    for move in moves:
        square = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[square] & (pawns | bishops)
        if targets.bit_count() < 2:
            continue
        child = context.child(move)
        support = child.attackers_mask(color, square) & queens
        if support and not any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[square])):
            yield Explanation(
                move, "queen_backs_knight_attacking_multiple_targets",
                ("A queen-backed knight attacks several opposing pieces or pawns.",),
                bindings=(("knight", square), ("covering_queen", chess.lsb(support))),
                lines=((move,),),
            )


@rule(moves=moves_by(chess.KNIGHT))
def knight_retreats_to_guard_two_pawns(context, moves):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    enemy_center_pawns = board.pieces_mask(chess.PAWN, not color) & CENTER
    if any(board.generate_legal_captures(from_mask=pawns, to_mask=enemy_center_pawns)):
        return
    for move in moves:
        if (move.to_square > move.from_square) == color or board.is_capture(move):
            continue
        defended = chess.BB_KNIGHT_ATTACKS[move.to_square] & pawns
        for pawn in chess.scan_forward(defended & CENTER):
            peers = defended & chess.BB_RANKS[chess.square_rank(pawn)] & ~chess.BB_SQUARES[pawn]
            if not peers or not board.attackers_mask(not color, pawn) & enemy_knights:
                continue
            if not context.captures_on_landing(move):
                yield Explanation(
                    move, "knight_retreats_to_guard_two_pawns",
                    ("The knight retreats to cover an attacked central pawn and a second pawn on its rank.",),
                    bindings=(("knight", move.to_square), ("central_pawn", pawn),
                              ("second_pawn", chess.lsb(peers))),
                    lines=((move,),),
                )


@rule()
def supported_knight_attacks_bishop_in_center(context):
    board = context.board
    color = board.turn
    forward = 8 if color else -8
    near_center = (chess.BB_D4 | chess.BB_E4) if color else (chess.BB_D5 | chess.BB_E5)
    far_center = (chess.BB_D5 | chess.BB_E5) if color else (chess.BB_D4 | chess.BB_E4)
    central_pawns = board.pieces_mask(chess.PAWN, not color) & far_center
    knights = board.pieces_mask(chess.KNIGHT, color)
    bishops = board.pieces_mask(chess.BISHOP, not color)
    queens = board.pieces_mask(chess.QUEEN, color)
    if not central_pawns or not bishops or not queens:
        return
    for move in board.generate_legal_moves(from_mask=knights, to_mask=near_center):
        landing = move.to_square
        pawn = landing + forward
        if not chess.BB_SQUARES[pawn] & central_pawns:
            continue
        attacked_bishops = chess.BB_KNIGHT_ATTACKS[landing] & bishops
        if not attacked_bishops:
            continue
        child = context.child(move)
        for queen in child.attackers(color, landing) & queens:
            if (chess.square_file(queen) == chess.square_file(landing)
                    or chess.square_rank(queen) == chess.square_rank(landing)):
                continue
            yield Explanation(
                move, "supported_knight_attacks_bishop_in_center",
                ("A queen on a diagonal backs the knight on a central square.",
                 "The knight blocks the opposing pawn ahead and attacks a bishop."),
                bindings=(("knight", landing), ("queen", queen), ("opposing_pawn", pawn),
                          ("bishop", chess.lsb(attacked_bishops))),
                lines=((move,),),
            )
