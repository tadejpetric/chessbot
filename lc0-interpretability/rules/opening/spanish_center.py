"""Pressure on the sole defender of a central pawn and the open f-pawn diagonal."""

import chess

from ..core import Explanation
from ..geometry import exchange_on
from ..queries import CENTER, EDGE_FILES, moves_by
from ..registry import rule


def contested_pawn_defenders(board, color):
    """A knight is the sole defender against an opposing knight."""
    for pawn in chess.scan_forward(board.pieces_mask(chess.PAWN, color) & CENTER):
        defenders = board.attackers_mask(color, pawn)
        if (chess.popcount(defenders) == 1 and defenders & board.knights
                and board.attackers_mask(not color, pawn) & board.knights):
            yield pawn, chess.lsb(defenders)


@rule(moves=moves_by(chess.BISHOP, capture=False, from_mask=chess.BB_BACKRANKS))
def bishop_pressures_sole_knight_defender(context, moves):
    board = context.board
    us = board.turn
    for pawn, knight in contested_pawn_defenders(board, not us):
        if exchange_on(board, pawn)[0]:
            continue  # The center pawn can already be won without attacking its defender.
        for move in moves:
            if (context.child(move).attacks_mask(move.to_square) & chess.BB_SQUARES[knight]
                    and not context.captures_on_landing(move)):
                yield Explanation(move, "bishop_develops_against_sole_knight_defender",
                                  ("A bishop develops against the only knight defending a contested central pawn.",),
                                  bindings=(("pawn", pawn), ("knight", knight)))


@rule(moves=moves_by(chess.PAWN, capture=False))
def preserve_knight_defender(context, moves):
    board = context.board
    us = board.turn
    for pawn, knight in contested_pawn_defenders(board, us):
        bishops = board.attackers_mask(not us, knight) & board.bishops
        if not bishops:
            continue
        for move in moves:
            end = move.to_square
            targets = chess.BB_PAWN_ATTACKS[us][end]
            if targets & bishops and chess.BB_SQUARES[end] & EDGE_FILES:
                yield Explanation(move, "edge_pawn_chases_bishop_attacking_sole_knight_defender",
                                  ("The edge pawn challenges a bishop attacking the sole defender of a central pawn.",),
                                  bindings=(("bishop", chess.lsb(targets & bishops)), ("knight", knight), ("pawn", pawn)))
            if (targets & chess.BB_SQUARES[pawn] and chess.BB_SQUARES[end] & (chess.BB_FILE_D | chess.BB_FILE_E)
                    and not context.captures_on_landing(move)):
                yield Explanation(move, "pawn_frees_knight_from_sole_defense_against_bishop",
                                  ("A pawn reinforces the center so the knight can be exchanged without losing it.",),
                                  bindings=(("pawn", pawn), ("knight", knight)))


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False))
def develop_against_flank_gambit(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        third = chess.BB_RANK_3 if us else chess.BB_RANK_6
        if not chess.BB_SQUARES[end] & third:
            continue
        for pawn in chess.scan_forward(chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.PAWN, us) & CENTER):
            attacks = board.attackers_mask(not us, pawn) & board.pawns & ~CENTER
            if (attacks and not board.is_attacked_by(us, pawn)
                    and board.has_castling_rights(us) and board.pieces_mask(chess.BISHOP, us) & ~chess.BB_BACKRANKS):
                yield Explanation(move, "knight_develops_to_defend_center_against_flank_gambit",
                                  ("A knight develops to the third rank and defends the center against an advanced flank pawn.",),
                                  bindings=(("pawn", pawn), ("attacker", chess.lsb(attacks))))


def missing_f_pawn(board, color):
    return not board.pieces_mask(chess.PAWN, color) & chess.BB_FILE_F


@rule()
def castle_around_missing_f_pawn(context):
    board = context.board
    us = board.turn
    for move in board.generate_castling_moves():
        if not board.is_kingside_castling(move):
            continue
        child = context.child(move)
        rook = child.king(us) - 1
        minors = child.attacks_mask(rook) & (board.bishops | board.knights) & board.occupied_co[us] & chess.BB_FILE_F
        if (missing_f_pawn(board, us) and chess.BB_SQUARES[rook] & child.rooks
                and minors and not exchange_on(child, chess.lsb(minors))[0]):
            yield Explanation(move, "castle_connects_rook_to_minor_on_half_open_f_file",
                              ("Castling brings a rook behind a minor piece on the half-open f-file"
                               " without leaving the minor piece on a losing square.",),
                              lines=((move,),))
        if (missing_f_pawn(board, not us) and board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_F
                and board.pieces_mask(chess.KNIGHT, not us) & chess.BB_FILE_F
                and board.pieces_mask(chess.BISHOP, us) & ~chess.BB_BACKRANKS):
            yield Explanation(move, "castle_behind_f_pawn_facing_half_open_file",
                              ("Castling puts the rook behind the f-pawn on the opponent's half-open file.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_on_open_king_diagonal(context, moves):
    board = context.board
    us = board.turn
    if not missing_f_pawn(board, not us):
        return
    enemy_home = 7 if us else 0
    castled = chess.square(6, enemy_home)
    fourth = chess.BB_RANK_4 if us else chess.BB_RANK_5
    for move in moves:
        end = move.to_square
        if not (chess.BB_SQUARES[end] & fourth and chess.between(end, castled) & chess.BB_FILE_F):
            continue
        if context.captures_on_landing(move):
            continue
        screen = chess.between(end, castled) & board.occupied
        if not screen and board.has_kingside_castling_rights(not us):
            yield Explanation(move, "bishop_controls_castling_square_on_open_diagonal",
                              ("The bishop controls the castling square through the missing f-pawn.",),
                              bindings=(("castling_square", castled),))
        if (board.king(not us) == castled and screen & board.pieces_mask(chess.KNIGHT, us) & CENTER
                and screen & board.pieces_mask(chess.BISHOP, not us)):
            yield Explanation(move, "bishop_backs_knight_on_exposed_castling_diagonal",
                              ("The bishop backs the central knight on a diagonal through an opposing bishop to the king.",),
                              bindings=(("knight", chess.lsb(screen & board.knights)), ("king", castled)))


@rule(moves=moves_by(chess.KING, to_mask=chess.BB_CORNERS, capture=False))
def king_steps_off_diagonal(context, moves):
    board = context.board
    us = board.turn
    exposed = not board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_G
    if not missing_f_pawn(board, us) and not exposed:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        if not chess.BB_SQUARES[start] & chess.BB_FILE_G or chess.square_rank(start) != chess.square_rank(end):
            continue
        if not board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_H:
            continue
        shelter = board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_H & chess.BB_KING_ATTACKS[end]
        if exposed and shelter and not board.attackers_mask(not us, chess.lsb(shelter)) & board.pawns:
            yield Explanation(move, "king_leaves_open_g_file_for_h_pawn_shelter",
                              ("The king steps off its open file to shelter behind the h-pawn.",),
                              lines=((move,),))
        shield = chess.BB_E3 if us else chess.BB_E6
        if (missing_f_pawn(board, us) and board.pieces_mask(chess.ROOK, us) & chess.BB_FILE_F
                and not board.pieces_mask(chess.PAWN, us) & shield):
            yield Explanation(move, "king_leaves_exposed_diagonal_beside_f_rook",
                              ("Behind the h-pawn the king steps off the diagonal exposed by the missing f-pawn.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN, from_mask=chess.BB_FILE_F, to_mask=CENTER))
def take_center_under_bishop_pressure(context, moves):
    board = context.board
    us = board.turn
    for pawn, knight in contested_pawn_defenders(board, us):
        if not board.attackers_mask(not us, knight) & board.bishops:
            continue
        for move in moves:
            if chess.BB_PAWN_ATTACKS[us][move.to_square] & board.attackers_mask(not us, pawn) & board.knights:
                yield Explanation(move, "f_pawn_takes_center_attacking_knight_to_relieve_pressure",
                                  ("A central capture attacks the knight pressing a pawn whose only defender faces a bishop.",),
                                  bindings=(("pawn", pawn), ("defender", knight)))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False))
def develop_for_half_open_file(context, moves):
    board = context.board
    us = board.turn
    if not (missing_f_pawn(board, us) and board.has_kingside_castling_rights(us)):
        return
    enemy_f_pawns = board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_F
    for move in moves:
        if not chess.BB_SQUARES[move.from_square] & chess.BB_FILE_F or context.captures_on_landing(move):
            continue
        if (context.child(move).attacks_mask(move.to_square) & enemy_f_pawns
                and not board.occupied_co[us] & chess.BB_FILE_G & chess.BB_BACKRANKS):
            yield Explanation(move, "bishop_develops_against_half_open_f_file_pawn",
                              ("The bishop attacks the opposing f-pawn while clearing the way to castle.",),
                              lines=((move,),))
        if (chess.BB_SQUARES[move.to_square] & chess.BB_FILE_E
                and any(board.is_pinned(us, knight) for knight in board.pieces(chess.KNIGHT, us))):
            yield Explanation(move, "bishop_prepares_castling_away_from_knight_pin",
                              ("With the f-pawn gone, the bishop develops close to the king to prepare castling out of a pin.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, to_mask=CENTER, capture=False))
def knight_attacks_bishop_on_half_open_file(context, moves):
    board = context.board
    us = board.turn
    if not missing_f_pawn(board, not us):
        return
    for move in moves:
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.BISHOP, not us) & chess.BB_FILE_F
        if targets and board.attackers_mask(us, end) & board.pawns:
            yield Explanation(move, "supported_center_knight_attacks_bishop_on_half_open_f_file",
                              ("The knight takes a pawn-supported central post attacking the bishop on the open side of the king.",),
                              bindings=(("bishop", chess.lsb(targets)),))


@rule(moves=moves_by(chess.BISHOP, target=chess.BISHOP, to_mask=chess.BB_FILE_F))
def bishop_recaptures_preserving_castling_shelter(context, moves):
    board = context.board
    us = board.turn
    if not board.has_kingside_castling_rights(us):
        return
    for move in moves:
        if not context.captures_on_landing(move) and any(board.generate_legal_captures(
                from_mask=board.pawns & chess.BB_FILE_G, to_mask=chess.BB_SQUARES[move.to_square])):
            yield Explanation(move, "bishop_takes_bishop_preserving_g_pawn_before_castling",
                              ("The bishop takes its counterpart and keeps the g-pawn in place for castling.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_G, target=chess.KNIGHT, to_mask=chess.BB_FILE_F))
def pawn_recaptures_in_front_of_rook(context, moves):
    board = context.board
    us = board.turn
    if not missing_f_pawn(board, us):
        return
    for move in moves:
        if (not context.captures_on_landing(move)
                and board.attackers_mask(us, move.to_square) & board.rooks & chess.BB_FILE_F):
            yield Explanation(move, "g_pawn_takes_knight_rebuilding_rook_backed_f_pawn",
                              ("The g-pawn captures a knight and restores an f-pawn in front of the rook.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS & chess.BB_FILE_G,
                    to_mask=chess.BB_FILE_F, capture=False))
def knight_develops_onto_half_open_file(context, moves):
    board = context.board
    us = board.turn
    if not missing_f_pawn(board, us) or not board.has_kingside_castling_rights(us):
        return
    for move in moves:
        attacked = chess.BB_KNIGHT_ATTACKS[move.to_square] & board.pieces_mask(chess.PAWN, not us) & CENTER
        if any(not board.is_attacked_by(not us, pawn) for pawn in chess.scan_forward(attacked)):
            yield Explanation(move, "knight_develops_on_half_open_f_file_attacking_loose_center",
                              ("The knight develops onto the half-open f-file with a threat against an undefended pawn.",),
                              lines=((move,),))
