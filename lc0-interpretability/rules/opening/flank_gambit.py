"""When a flank pawn is offered alongside a blocked c-pawn."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.PAWN, capture=False, from_mask=chess.BB_FILE_D))
def close_behind_advanced_d_pawn(context, moves):
    board = context.board
    us = board.turn
    step = 8 if us else -8
    enemy = board.pieces_mask(chess.PAWN, not us)
    for move in moves:
        post = move.to_square
        if move.promotion or post - move.from_square != step or not chess.BB_SQUARES[post + step] & enemy & CENTER:
            continue
        c, e = post + step - 1, post + step + 1
        if (not board.pieces_mask(chess.PAWN, us) & chess.BB_SQUARES[c]
                or not enemy & chess.BB_SQUARES[c + step] or board.piece_at(e)):
            continue
        if chess.BB_PAWN_ATTACKS[not us][e] & board.pieces_mask(chess.KNIGHT, us):
            yield Explanation(move, "d_pawn_supports_locked_c_pawn_and_restrains_knight_chase",
                              ("The d-pawn stops behind the opposing d-pawn, supporting the locked c-pawn"
                               " and controlling the e-pawn advance that would attack the knight.",),
                              bindings=(("pawn", c), ("restricted", e)), lines=((move,),))


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, capture=False))
def challenge_advanced_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        child = context.child(move)
        guards = child.attackers_mask(us, end) & (board.rooks | board.bishops)
        if not (guards & board.rooks and guards & board.bishops & chess.BB_BACKRANKS):
            continue
        for take in context.captures_on_landing(move):
            if (board.piece_type_at(take.from_square) != chess.PAWN or not child.attacks_mask(end)
                    & chess.BB_SQUARES[take.from_square]):
                continue
            taken = play(child, take)
            backs = tuple(taken.generate_legal_captures(from_mask=guards, to_mask=chess.BB_SQUARES[end]))
            if len({taken.piece_type_at(m.from_square) for m in backs}) == 2:
                yield Explanation(move, "edge_pawn_challenges_advanced_pawn_with_bishop_and_rook_recaptures",
                                  ("The edge pawn challenges an advanced pawn. Taking opens the file"
                                   " and allows either the rook or a developing bishop to recapture.",),
                                  lines=tuple((move, take, back) for back in backs))


@rule(moves=moves_by(chess.PAWN, capture=False))
def uncover_recapture(context, moves):
    board = context.board
    us = board.turn
    pawns = board.pieces_mask(chess.PAWN, us) & (chess.BB_FILE_B | chess.BB_FILE_G)
    if not pawns:
        return
    for move in moves:
        bishops = board.attackers_mask(us, move.from_square) & board.bishops & chess.BB_BACKRANKS
        if not bishops:
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=board.pawns & EDGE_FILES, to_mask=pawns):
            taken = play(child, take)
            for back in taken.generate_legal_captures(from_mask=bishops, to_mask=chess.BB_SQUARES[take.to_square]):
                if (board.attacks_mask(back.from_square) & chess.BB_SQUARES[take.to_square]
                        or exchange_on(play(taken, back), back.to_square)[0] or exchange_on(child, move.to_square)[0]):
                    continue
                yield Explanation(move, "pawn_opens_bishop_recapture_against_edge_pawn",
                                  ("The pawn opens a diagonal so that the bishop can take back if the"
                                   " enemy edge pawn captures.",), lines=((move, take, back),))
                if (abs(move.to_square - move.from_square) == 8 and
                        chess.BB_SQUARES[move.from_square] & (chess.BB_RANK_2 if us else chess.BB_RANK_7)):
                    longer = chess.Move(move.from_square, move.to_square * 2 - move.from_square)
                    if longer in moves:
                        cost, line = exchange_on(context.child(longer), longer.to_square)
                        if cost:
                            yield Explanation(move, "short_push_frees_bishop_avoiding_loss_on_double_push",
                                              ("Both advances can free the bishop. The longer advance"
                                               " loses material to an immediate capture.",),
                                              lines=((move, take, back), (longer, *line)))


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, target=chess.PAWN))
def clear_rook_file(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        file = chess.BB_FILES[chess.square_file(move.from_square)]
        rooks = board.attackers_mask(us, move.from_square) & board.rooks & file
        if not rooks or context.captures_on_landing(move):
            continue
        child = context.child(move)
        for rook in chess.scan_forward(rooks):
            target = child.attacks_mask(rook) & file & board.pieces_mask(chess.PAWN, not us)
            if target:
                yield Explanation(move, "edge_pawn_wins_pawn_opening_rook_line_to_enemy_pawn",
                                  ("The edge pawn wins a pawn with no immediate recapture, opening"
                                   " its rook's line to the opposing edge pawn.",),
                                  bindings=(("rook", rook), ("target", chess.lsb(target))), lines=((move,),))


@rule(moves=moves_by(chess.PAWN, to_mask=CENTER, capture=False))
def extend_supported_chain(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if abs(end - move.from_square) != 16:
            continue
        supported = chess.BB_PAWN_ATTACKS[us][end] & CENTER & board.pieces_mask(chess.PAWN, us)
        cover = board.attackers_mask(us, end) & board.pawns & ~CENTER
        if not supported or not cover:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.KNIGHT:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=cover, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "double_push_links_flank_pawn_to_advanced_center_pawn",
                                  ("A two-square push links the flank pawn to an advanced central pawn."
                                   " A knight capture allows a pawn recapture maintaining the chain.",),
                                  lines=((move, take, back),))


@rule(moves=moves_by(chess.PAWN, capture=False))
def restrict_knight_development(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_8 if us else chess.BB_RANK_1
    knights = board.pieces_mask(chess.KNIGHT, not us) & home
    if not knights:
        return
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(us, end) & board.pawns:
            continue
        child = context.child(move)
        if exchange_on(child, end)[0]:
            continue
        for knight in chess.scan_forward(knights):
            exits = child.attacks_mask(end) & chess.BB_KNIGHT_ATTACKS[knight] & ~child.occupied
            if exits.bit_count() != 2:
                continue
            lines = []
            for develop in child.generate_legal_moves(from_mask=chess.BB_SQUARES[knight], to_mask=exits):
                after = play(child, develop)
                take = chess.Move(end, develop.to_square)
                if after.is_legal(take):
                    lines.append((move, develop, take))
            if len(lines) == 2:
                yield Explanation(move, "supported_pawn_push_denies_both_third_rank_knight_exits",
                                  ("A supported pawn advance takes away both knight development squares"
                                   " on the third rank.",), lines=tuple(lines))
