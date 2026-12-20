"""Pawn chains, tempo and minor-piece development after an early e-pawn advance."""

import chess

from ..core import Explanation
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_E, capture=False, to_mask=CENTER))
def match_knight_defended_center(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        pawn = end + (8 if us else -8)
        if (abs(end - move.from_square) == 16 and chess.BB_SQUARES[pawn] & board.pieces_mask(chess.PAWN, not us)
                and board.attackers_mask(us, pawn) & board.knights
                and board.attackers_mask(not us, pawn) & board.knights
                and not context.captures_on_landing(move)):
            yield Explanation(move, "e_pawn_meets_knight_contested_center",
                              ("The e-pawn locks the center against an opposing pawn attacked and defended by knights.",),
                              lines=((move,),))


def advanced_e_pawn(board, color):
    return board.pieces_mask(chess.PAWN, color) & (chess.BB_E5 if color else chess.BB_E4)


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_F, capture=False))
def f_pawn_supports_advanced_e_pawn(context, moves):
    board = context.board
    us = board.turn
    own = advanced_e_pawn(board, us)
    if not own:
        return
    pawn = chess.lsb(own)
    retreat_rank = chess.BB_RANK_7 if us else chess.BB_RANK_2
    attackers = board.attackers_mask(not us, pawn) & board.knights & retreat_rank
    for move in moves:
        if (attackers and abs(move.to_square - move.from_square) == 16 and own & chess.BB_PAWN_ATTACKS[us][move.to_square]
                and not context.captures_on_landing(move)):
            yield Explanation(move, "f_pawn_supports_advanced_e_pawn_against_retreated_knight",
                              ("The f-pawn reinforces the advanced e-pawn against a knight on its second rank.",),
                              bindings=(("pawn", pawn), ("knight", chess.lsb(attackers))))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_C))
def break_e_pawn_chain(context, moves):
    board = context.board
    us = board.turn
    enemy = advanced_e_pawn(board, not us)
    if not enemy:
        return
    bases = board.attackers_mask(not us, chess.lsb(enemy)) & board.pawns & chess.BB_FILE_D
    for move in moves:
        end = move.to_square
        if not board.is_capture(move) and bases & chess.BB_PAWN_ATTACKS[us][end]:
            yield Explanation(move, "c_pawn_hits_base_of_advanced_e_pawn_chain",
                              ("The c-pawn challenges the d-pawn supporting the advanced e-pawn.",),
                              lines=((move,),))
        if (chess.BB_SQUARES[end] & bases
                and chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.KNIGHT, not us)):
            yield Explanation(move, "c_pawn_takes_chain_base_with_knight_tempo",
                              ("The c-pawn removes the base of the chain and attacks a knight.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_moves_under_pawn_pressure(context, moves):
    board = context.board
    us = board.turn
    if not advanced_e_pawn(board, us):
        return
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    for move in moves:
        start, end = move.from_square, move.to_square
        attacked = chess.BB_KNIGHT_ATTACKS[end]
        targets = attacked & board.pieces_mask(chess.PAWN, not us) & CENTER
        if not targets or context.captures_on_landing(move):
            continue
        if (targets & board.attackers_mask(not us, start)
                and attacked & seventh and chess.BB_SQUARES[end] & chess.BB_FILE_B):
            yield Explanation(move, "knight_evades_counterattacking_center_pawn_and_eyeing_seventh",
                              ("The knight attacks the pawn that chased it and gains access to the seventh rank.",),
                              lines=((move,),))
        if (chess.BB_SQUARES[start] & home and attacked & advanced_e_pawn(board, us)
                and any(board.attackers_mask(us, pawn) & board.knights for pawn in chess.scan_forward(targets))):
            yield Explanation(move, "knight_develops_attacking_intruder_and_protecting_e_pawn",
                              ("The knight develops to attack the intruding pawn again while guarding the advanced e-pawn.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, check=True, capture=False))
def checking_queen_attacks_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        targets = context.child(move).attacks_mask(end) & board.pieces_mask(chess.KNIGHT, not us)
        if (targets and not context.captures_on_landing(move)
                and chess.BB_SQUARES[end] & (chess.BB_FILE_A | chess.BB_FILE_H)):
            yield Explanation(move, "queen_checks_from_edge_attacking_knight",
                              ("The queen checks from the edge and attacks a knight at the same time.",),
                              bindings=(("knight", chess.lsb(targets)),))


@rule(moves=moves_by(chess.KNIGHT, target=chess.PAWN, to_mask=CENTER))
def spare_knight_recovers_pawn(context, moves):
    board = context.board
    us = board.turn
    pawn = advanced_e_pawn(board, us)
    if not pawn:
        return
    for move in moves:
        if chess.BB_KNIGHT_ATTACKS[move.from_square] & pawn:
            continue
        for other in moves:
            if other.to_square == move.to_square and chess.BB_KNIGHT_ATTACKS[other.from_square] & pawn:
                yield Explanation(move, "knight_recovers_center_pawn_preserving_e_pawn_guard",
                                  ("Both knights can take. This capture keeps the other knight guarding the advanced e-pawn.",),
                                  lines=((move,), (other,)))


@rule(moves=moves_by(chess.KNIGHT, target=chess.KNIGHT, to_mask=CENTER))
def knight_exchange_draws_e_pawn_guard(context, moves):
    board = context.board
    us = board.turn
    pawn = advanced_e_pawn(board, not us)
    if not pawn:
        return
    for move in moves:
        if not chess.BB_KNIGHT_ATTACKS[move.from_square] & pawn:
            continue
        for reply in context.captures_on_landing(move):
            if board.piece_type_at(reply.from_square) == chess.KNIGHT and chess.BB_KNIGHT_ATTACKS[reply.from_square] & pawn:
                yield Explanation(move, "knight_exchange_draws_guard_of_advanced_e_pawn",
                                  ("The knight contesting the e-pawn offers a trade drawing its opposing guard away.",),
                                  lines=((move, reply),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS & chess.BB_FILE_C, capture=False))
def support_central_knight_with_bishop(context, moves):
    board = context.board
    us = board.turn
    if not advanced_e_pawn(board, us):
        return
    targets = board.pieces_mask(chess.KNIGHT, us) & CENTER
    for move in moves:
        for knight in chess.scan_forward(context.child(move).attacks_mask(move.to_square) & targets):
            if board.attackers_mask(not us, knight) & board.knights:
                yield Explanation(move, "queen_bishop_develops_behind_contested_center_knight",
                                  ("The queen bishop develops to back a knight challenged beside the advanced e-pawn.",),
                                  bindings=(("knight", knight),))


@rule(moves=moves_by(chess.QUEEN, from_mask=chess.BB_BACKRANKS, capture=False))
def queen_attacks_central_knight_and_home_pawn(context, moves):
    board = context.board
    us = board.turn
    if not board.has_castling_rights(us) or board.pieces_mask(chess.BISHOP, us) & chess.BB_FILE_F & chess.BB_BACKRANKS:
        return
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for move in moves:
        end = move.to_square
        targets = context.child(move).attacks_mask(end) & board.occupied_co[not us]
        if (targets & board.knights & CENTER and targets & board.pawns & seventh
                and not context.captures_on_landing(move)):
            yield Explanation(move, "queen_attacks_central_knight_and_home_pawn_before_castling",
                              ("Before castling, the queen attacks a central knight and a pawn on its home rank.",),
                              lines=((move,),))


def facing_advanced_e_pawn(context):
    return advanced_e_pawn(context.board, not context.board.turn)


@rule(when=facing_advanced_e_pawn)
def knight_liberates_queen_bishop(context):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    if board.has_castling_rights(us) or not board.pieces_mask(chess.BISHOP, us) & home & chess.BB_FILE_C:
        return
    for move in context.query(moves_by(chess.KNIGHT, from_mask=second & chess.BB_FILE_D, to_mask=chess.BB_FILE_C,
                                      capture=False)):
        if (chess.BB_KNIGHT_ATTACKS[move.to_square] & CENTER and board.attackers_mask(us, move.to_square) & board.bishops
                and not context.captures_on_landing(move)):
            yield Explanation(move, "knight_clears_queen_bishop_after_castling",
                              ("The knight frees the queen bishop and contests the center from a bishop-protected square.",),
                              lines=((move,),))


@rule(when=facing_advanced_e_pawn)
def bishop_backs_knight_and_opens_rook_file(context):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    knights = board.pieces_mask(chess.KNIGHT, us) & chess.BB_FILE_C
    if chess.popcount(knights) < 2:
        return
    for move in context.query(moves_by(chess.BISHOP, from_mask=home & chess.BB_FILE_C, capture=False)):
        child = context.child(move)
        if (child.attacks_mask(move.to_square) & knights
                and child.attackers_mask(us, move.from_square) & board.rooks & chess.BB_CORNERS):
            yield Explanation(move, "bishop_defends_doubled_knights_clearing_rook_entry",
                              ("The bishop guards one of the knights on the c-file and opens a path for the corner rook.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_C, capture=False))
def pawn_reinforces_center_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        protected = chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.KNIGHT, us) & CENTER
        for knight in chess.scan_forward(protected):
            if board.attackers_mask(not us, knight) & board.knights and board.attackers_mask(us, knight) & board.bishops:
                yield Explanation(move, "c_pawn_reinforces_bishop_backed_knight_under_knight_attack",
                                  ("A pawn reinforces a knight defended by a bishop and attacked by an opposing knight.",),
                                  bindings=(("knight", knight),))


@rule(when=facing_advanced_e_pawn)
def rook_backs_knight_on_c_file(context):
    board = context.board
    us = board.turn
    if board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_C:
        return
    for move in context.query(moves_by(chess.ROOK, from_mask=chess.BB_CORNERS, to_mask=chess.BB_FILE_C, capture=False)):
        knights = context.child(move).attacks_mask(move.to_square) & board.pieces_mask(chess.KNIGHT, us) & chess.BB_FILE_C
        if knights:
            yield Explanation(move, "corner_rook_backs_knight_on_half_open_c_file",
                              ("The corner rook occupies the c-file behind a knight after the c-pawn has gone.",),
                              bindings=(("knight", chess.lsb(knights)),))


@rule(moves=moves_by(chess.KING, to_mask=chess.BB_CORNERS, capture=False))
def king_leaves_diagonal_after_f_pawn_advance(context, moves):
    board = context.board
    us = board.turn
    if not advanced_e_pawn(board, us):
        return
    pawns = board.pieces_mask(chess.PAWN, us)
    if not pawns & chess.BB_FILE_F & (chess.BB_RANK_4 if us else chess.BB_RANK_5):
        return
    for move in moves:
        if (chess.BB_SQUARES[move.from_square] & chess.BB_FILE_G & chess.BB_BACKRANKS
                and chess.BB_KING_ATTACKS[move.to_square] & pawns & chess.BB_FILE_H):
            yield Explanation(move, "king_leaves_diagonal_behind_advanced_e_and_f_pawns",
                              ("The king steps into the corner off the diagonal exposed by its f-pawn advance.",),
                              lines=((move,),))


@rule(when=facing_advanced_e_pawn)
def center_pawn_captures_flank_challenger(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.PAWN, from_mask=CENTER, target=chess.PAWN, to_mask=chess.BB_FILE_C)):
        if (board.pieces_mask(chess.KNIGHT, us) & chess.BB_FILE_C
                and board.pieces_mask(chess.KNIGHT, not us) & CENTER):
            yield Explanation(move, "central_pawn_takes_c_pawn_beside_contested_knight",
                              ("The central pawn removes the c-pawn challenge beside an opposing knight in the center.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, from_mask=chess.BB_BACKRANKS, capture=False))
def queen_backs_active_bishop_and_knight(context, moves):
    board = context.board
    us = board.turn
    if not advanced_e_pawn(board, us):
        return
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    for move in moves:
        end = move.to_square
        guarded = context.child(move).attacks_mask(end) & board.occupied_co[us]
        if (chess.BB_SQUARES[end] & second and guarded & board.bishops & chess.BB_FILE_C & ~chess.BB_BACKRANKS
                and guarded & board.knights and not context.captures_on_landing(move)):
            yield Explanation(move, "queen_backs_c_file_bishop_and_knight_from_second_rank",
                              ("The queen develops to support a bishop on the c-file and guard a knight.",),
                              lines=((move,),))
