"""Knight outposts."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule()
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
        if context.captures_on_landing(move):
            continue
        yield Explanation(
            move, "knight_evades_pawn_to_own_center",
            ("The knight leaves the pawn's attack and reaches a central square on its own side.",
             "The opponent has no immediate legal capture on the landing square."),
            bindings=(("knight", landing), ("attacking_pawn", chess.lsb(pawn_attackers))),
            lines=((move,),),
        )


@rule()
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


@rule()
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


@rule()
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


@rule(moves=moves_by(chess.KNIGHT, to_mask=CENTER))
def knight_takes_outpost_to_avoid_pawn_fork(context, moves):
    board = context.board
    color = board.turn
    own_pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces(chess.PAWN, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    if knights.bit_count() < 2:
        return
    step = -8 if color else 8
    for move in moves:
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


@rule()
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


@rule()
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


@rule(moves=moves_by(chess.KNIGHT, to_mask=CENTER))
def attacked_knight_takes_pawn_supported_center(context, moves):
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
    for move in moves:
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


@rule()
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
            if context.captures_on_landing(move):
                continue
            yield Explanation(
                move, "edge_pawn_covers_knight_entry",
                ("The edge pawn covers a square the opposing knight could reach.",
                 "The other shelter pawns stay home while an opposing heavy piece has a line to the back rank."),
                bindings=(("pawn", move.to_square), ("covered_square", covered),
                          ("knight", chess.lsb(knight_sources))),
                lines=((move,),),
            )
