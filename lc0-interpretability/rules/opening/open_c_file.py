"""Development on the open c-file and the knight route to a protected outpost."""

import chess

from ..core import Explanation
from ..geometry import exchange_on
from ..queries import CENTER, EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, to_mask=chess.BB_FILE_C, capture=False))
def develop_towards_queen_chase(context, moves):
    board = context.board
    us = board.turn
    enemy = board.pieces_mask(chess.QUEEN, not us)
    outpost = chess.C5 if us else chess.C4
    if board.pawns & chess.BB_FILE_C or not enemy:
        return
    guards = board.attackers_mask(us, outpost) & board.pawns
    if not guards & chess.BB_FILE_D or not guards & chess.BB_FILE_B:
        return
    for move in moves:
        if exchange_on(context.child(move), move.to_square)[0]:
            continue
        via = chess.BB_KNIGHT_ATTACKS[move.to_square] & EDGE_FILES & ~board.occupied
        for square in chess.scan_forward(via & chess.BB_KNIGHT_ATTACKS[outpost]):
            targets = chess.BB_KNIGHT_ATTACKS[square] & enemy
            if targets:
                yield Explanation(move, "knight_develops_toward_queen_chase_and_pawn_backed_outpost",
                                  ("From the c-file the knight can head to the edge to attack the queen."
                                   " A further hop reaches a square guarded by both the b- and d-pawns.",),
                                  bindings=(("via", square), ("queen", chess.lsb(targets)), ("outpost", outpost)),
                                  lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS & chess.BB_FILE_C, capture=False))
def clear_open_file_for_rook(context, moves):
    board = context.board
    us = board.turn
    if board.pawns & chess.BB_FILE_C:
        return
    pawns = board.pieces_mask(chess.PAWN, us)
    for move in moves:
        child = context.child(move)
        rooks = child.attackers_mask(us, move.from_square) & board.rooks & chess.BB_CORNERS
        if not rooks or context.captures_on_landing(move):
            continue
        for support in chess.scan_forward(child.attacks_mask(move.to_square) & pawns & chess.BB_FILE_E):
            if child.attacks_mask(support) & pawns & CENTER:
                yield Explanation(move, "bishop_guards_pawn_chain_clearing_open_c_file_for_rook",
                                  ("The bishop develops to guard the e-pawn supporting the center."
                                   " The corner rook gains access to the open c-file.",),
                                  bindings=(("rook", chess.lsb(rooks)), ("support", support)), lines=((move,),))


@rule(moves=moves_by(chess.ROOK, from_mask=chess.BB_CORNERS, to_mask=chess.BB_BACKRANKS & chess.BB_FILE_C,
                     capture=False))
def occupy_file_behind_queen(context, moves):
    board = context.board
    us = board.turn
    if board.pawns & chess.BB_FILE_C:
        return
    other = board.pieces_mask(chess.ROOK, us) & chess.BB_FILE_F
    for move in moves:
        end = move.to_square
        backed = context.child(move).attacks_mask(end) & board.pieces_mask(chess.QUEEN, us) & chess.BB_FILE_C
        if not backed or not other or context.captures_on_landing(move):
            continue
        rook = chess.lsb(other)
        guarded = board.attacks_mask(rook) & board.pieces_mask(chess.KNIGHT, us) & chess.BB_FILE_F
        if guarded and board.is_legal(chess.Move(rook, end)):
            yield Explanation(move, "corner_rook_joins_queen_on_open_c_file_preserving_knight_guard",
                              ("Both rooks can join the queen on the open c-file."
                               " The corner rook leaves the other rook covering its knight.",),
                              bindings=(("queen", chess.lsb(backed)), ("knight", chess.lsb(guarded))),
                              lines=((move,), (chess.Move(rook, end),)))


@rule(moves=moves_by(chess.QUEEN, from_mask=chess.BB_FILE_B, to_mask=chess.BB_BACKRANKS, capture=False))
def escape_before_c_file_chase(context, moves):
    board = context.board
    us = board.turn
    opposing = board.pieces_mask(chess.QUEEN, not us) & chess.BB_FILE_C
    if not opposing or board.pawns & chess.BB_FILE_C:
        return
    for move in moves:
        if not board.attackers_mask(not us, move.from_square) & board.knights or context.captures_on_landing(move):
            continue
        child = context.child(move)
        for queen in chess.scan_forward(opposing):
            knights = child.attacks_mask(queen) & child.pieces_mask(chess.KNIGHT, us) & chess.BB_FILE_C
            for knight in chess.scan_forward(knights):
                for push in child.generate_legal_moves(from_mask=child.pawns & chess.BB_FILE_B):
                    if child.is_capture(push) or not chess.BB_PAWN_ATTACKS[not us][push.to_square] & chess.BB_SQUARES[knight]:
                        continue
                    entry = chess.square(2, 1 if us else 6)
                    if child.attacks_mask(move.to_square) & chess.BB_SQUARES[entry]:
                        yield Explanation(move, "queen_escapes_to_back_rank_covering_c_file_entry_after_knight_chase",
                                          ("The attacked queen returns to the back rank off the open c-file."
                                           " It covers the entry square behind the knight, which can be chased"
                                           " by the b-pawn to open the opposing queen's line.",),
                                          bindings=(("entry", entry), ("knight", knight), ("queen", queen)),
                                          lines=((move, push),))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_B, capture=False))
def drive_knight_from_bishop_diagonal(context, moves):
    board = context.board
    us = board.turn
    bishops = board.pieces_mask(chess.BISHOP, us) & chess.BB_FILE_C & chess.BB_BACKRANKS
    if not bishops:
        return
    support = board.attacks_mask(chess.lsb(bishops)) & board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_E
    for move in moves:
        attacked = chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.KNIGHT, not us)
        for knight in chess.scan_forward(attacked):
            targets = chess.BB_KNIGHT_ATTACKS[knight]
            for pawn in chess.scan_forward(support & targets):
                between = chess.between(chess.lsb(bishops), pawn)
                if targets & between and not exchange_on(context.child(move), move.to_square)[0]:
                    yield Explanation(move, "b_pawn_chases_knight_controlling_bishop_development_square",
                                      ("The b-pawn chases the knight attacking both the e-pawn and the square"
                                       " where the bishop can develop while maintaining its defense.",),
                                      bindings=(("knight", knight), ("pawn", pawn), ("entry", chess.lsb(between))),
                                      lines=((move,),))


@rule(moves=moves_by(chess.PAWN, capture=False))
def chase_knight_with_bishop_cover(context, moves):
    board = context.board
    us = board.turn
    if board.pawns & chess.BB_FILE_C:
        return
    knights = board.pieces_mask(chess.KNIGHT, not us) & chess.BB_FILE_C
    for move in moves:
        end = move.to_square
        targets = chess.BB_PAWN_ATTACKS[us][end] & knights
        if not targets or move.promotion or not board.attackers_mask(us, end) & board.bishops:
            continue
        if board.piece_at(end + (8 if us else -8)) or context.captures_on_landing(move):
            continue
        yield Explanation(move, "bishop_supported_pawn_chases_knight_off_open_c_file_with_room_to_advance",
                          ("The bishop covers a pawn advance against the knight on the open c-file."
                           " The pawn cannot be taken immediately and the next square is clear.",),
                          bindings=(("knight", chess.lsb(targets)),), lines=((move,),))
