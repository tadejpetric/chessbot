"""Development behind opposed king pawns and pressure on the wings."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, moves_by
from ..registry import rule


def locked_king_pawns(context):
    board = context.board
    return (board.pieces_mask(chess.PAWN, chess.WHITE) & chess.BB_E4
            and board.pieces_mask(chess.PAWN, chess.BLACK) & chess.BB_E5)


@rule(when=locked_king_pawns)
def prepare_kingside_fianchetto(context):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    if not board.pieces_mask(chess.PAWN, us) & third & chess.BB_FILE_D:
        return
    for move in context.query(moves_by(chess.PAWN, to_mask=third & chess.BB_FILE_G, capture=False)):
        if (board.attackers_mask(us, move.from_square) & board.bishops
                and not board.pieces_mask(chess.BISHOP, us) & ~chess.BB_BACKRANKS):
            yield Explanation(move, "prepare_fianchetto_behind_locked_king_pawns",
                              ("With the d-pawn supporting the locked e-pawn, the g-pawn opens a bishop diagonal.",),
                              lines=((move,),))


@rule(when=locked_king_pawns)
def attack_advanced_bishop(context):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    for move in context.query(moves_by(chess.PAWN, capture=False, to_mask=third & chess.BB_FILE_H)):
        targets = chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.BISHOP, not us)
        for bishop in chess.scan_forward(targets):
            if board.attacks_mask(bishop) & board.pieces_mask(chess.KNIGHT, us):
                yield Explanation(move, "edge_pawn_chases_bishop_attacking_knight",
                                  ("With the e-pawns locked, the edge pawn challenges a bishop attacking a knight.",),
                                  bindings=(("bishop", bishop),))


@rule(when=locked_king_pawns)
def attacked_bishop_exchanges_for_knight(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.BISHOP, target=chess.KNIGHT)):
        if board.attackers_mask(not us, move.from_square) & board.pawns:
            yield Explanation(move, "chased_bishop_trades_for_knight_in_closed_center",
                              ("The bishop evades a pawn by trading for a knight beside the locked center.",),
                              lines=((move,),))


@rule(when=locked_king_pawns)
def recaptures_beside_locked_center(context):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    for move in context.query(moves_by(chess.QUEEN, target=chess.BISHOP, to_mask=third)):
        if board.attackers_mask(us, move.to_square) & board.bishops and not context.captures_on_landing(move):
            yield Explanation(move, "queen_takes_bishop_preserving_fianchetto",
                              ("The queen takes the bishop while leaving a defending bishop in place.",),
                              lines=((move,),))
    for move in context.query(moves_by(chess.KNIGHT, target=chess.BISHOP, to_mask=third)):
        if board.attackers_mask(us, move.to_square) & board.bishops and board.attackers_mask(us, move.to_square) & board.pawns:
            yield Explanation(move, "knight_takes_bishop_preserving_bishop",
                              ("The knight recovers the bishop while a defending bishop stays in place.",),
                              lines=((move,),))


@rule(when=locked_king_pawns)
def reinforce_locked_pawn(context):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    own = board.pieces_mask(chess.PAWN, us) & CENTER & chess.BB_FILE_E
    for move in context.query(moves_by(chess.KNIGHT, from_mask=home, capture=False, to_mask=second)):
        if (chess.BB_KNIGHT_ATTACKS[move.to_square] & own
                and not board.attackers_mask(us, chess.lsb(own)) & board.pawns):
            yield Explanation(move, "knight_develops_behind_locked_center",
                              ("A home knight develops to the second rank to defend the locked e-pawn.",),
                              lines=((move,),))
    # A pawn lever can dissolve the chain immediately. The quiet queen
    # development here presumes the locked pawn will still need support.
    if board.attackers_mask(not us, chess.lsb(own)) & board.pawns:
        return
    for move in context.query(moves_by(chess.QUEEN, from_mask=home, capture=False, to_mask=second)):
        if (context.child(move).attacks_mask(move.to_square) & own
                and not board.has_castling_rights(us) and board.knights):
            yield Explanation(move, "queen_defends_locked_center_from_second_rank",
                              ("The queen develops to the second rank to defend the locked e-pawn.",),
                              lines=((move,),))


@rule(when=locked_king_pawns)
def queenside_space(context):
    board = context.board
    us = board.turn
    fourth = chess.BB_RANK_4 if us else chess.BB_RANK_5
    for move in context.query(moves_by(chess.PAWN, to_mask=fourth, capture=False)):
        end = move.to_square
        targets = chess.BB_PAWN_ATTACKS[us][end]
        if (chess.BB_SQUARES[end] & chess.BB_FILE_B and targets & board.pieces_mask(chess.KNIGHT, not us)
                and board.attackers_mask(us, end) & board.pawns):
            if board.pieces_mask(chess.ROOK, us) & chess.BB_FILE_E:
                yield Explanation(move, "b_pawn_chases_knight_with_center_rook",
                                  ("A rook already occupies the e-file when the b-pawn attacks the knight.",),
                                  lines=((move,),))
            yield Explanation(move, "b_pawn_chases_knight_with_support",
                              ("The supported b-pawn attacks a knight beside the locked center.",),
                              lines=((move,),))
        if (chess.BB_SQUARES[end] & chess.BB_FILE_A and not targets & board.occupied
                and any(board.attackers_mask(not us, target) & board.pawns for target in chess.scan_forward(targets))):
            yield Explanation(move, "a_pawn_contests_queenside_expansion",
                              ("The a-pawn controls a potential b-pawn expansion square also covered by an enemy pawn.",),
                              lines=((move,),))


@rule(when=locked_king_pawns)
def attacked_knight_returns_inward(context):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    for move in context.query(moves_by(chess.KNIGHT, capture=False, to_mask=third & chess.BB_FILE_E)):
        if (board.attackers_mask(not us, move.from_square) & board.pawns
                and board.pieces_mask(chess.PAWN, us) & chess.BB_SQUARES[move.to_square + (8 if us else -8)]
                and not context.captures_on_landing(move)):
            yield Explanation(move, "chased_knight_retreats_behind_locked_pawn",
                              ("The knight escapes a pawn attack by stepping behind its own locked e-pawn.",),
                              lines=((move,),))


@rule(when=locked_king_pawns)
def challenge_advanced_b_pawn(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_A, capture=False)):
        if (abs(move.to_square - move.from_square) == 16
                and chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.PAWN, not us)):
            yield Explanation(move, "a_pawn_break_beside_locked_center",
                              ("With the king pawns locked, the a-pawn challenges an advanced b-pawn.",),
                              lines=((move,),))


@rule(when=locked_king_pawns)
def queenside_routes_against_locked_center(context):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    own = board.pieces_mask(chess.PAWN, us)
    opposing = board.pieces_mask(chess.PAWN, not us)
    flank = chess.BB_FILE_A & third
    if board.has_kingside_castling_rights(not us):
        for move in context.query(moves_by(chess.BISHOP, from_mask=home & chess.BB_FILE_C, to_mask=flank, capture=False)):
            pawns = context.child(move).attacks_mask(move.to_square) & opposing & chess.BB_FILE_D
            if (pawns and board.attackers_mask(not us, chess.E5 if us else chess.E4) & pawns
                    and not context.captures_on_landing(move)):
                yield Explanation(move, "bishop_develops_on_a_file_against_king_pawn_support",
                                  ("Through the vacant b-pawn square, the bishop attacks the d-pawn"
                                   " supporting the center before the opposing king castles.",),
                                  lines=((move,),))
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_A, capture=False)):
        end = move.to_square
        if abs(end - move.from_square) != 16 or context.captures_on_landing(move):
            continue
        step = end + (8 if us else -8)
        targets = chess.BB_PAWN_ATTACKS[us][step] & board.pieces_mask(chess.QUEEN, not us)
        if (targets and not board.piece_at(step) and board.attackers_mask(us, step) & board.knights
                and context.child(move).attackers_mask(us, end) & board.rooks & chess.BB_FILE_A):
            yield Explanation(move, "rook_pawn_prepares_knight_backed_chase_of_queen",
                              ("The rook's pawn can take two steps and then attack the queen"
                               " with knight support on its next advance.",),
                              bindings=(("entry", step), ("queen", chess.lsb(targets))), lines=((move,),))
    if not own & third & chess.BB_FILE_D:
        return
    for move in context.query(moves_by(chess.BISHOP, from_mask=home & chess.BB_FILE_C,
                                      to_mask=third & chess.BB_FILE_E, capture=False)):
        targets = context.child(move).attacks_mask(move.to_square)
        knights = targets & board.pieces_mask(chess.KNIGHT, not us) & chess.BB_FILE_B
        if (knights and targets & own & chess.BB_FILE_F and board.attackers_mask(us, move.to_square) & own
                and not context.captures_on_landing(move)):
            yield Explanation(move, "queen_bishop_develops_behind_locked_center_against_flank_knight",
                              ("The bishop develops behind the locked e-pawn, guards the f-pawn"
                               " and looks down the diagonal at the opposing knight.",),
                              bindings=(("knight", chess.lsb(knights)),), lines=((move,),))


@rule(when=locked_king_pawns)
def queen_escapes_onto_half_open_file(context):
    board = context.board
    us = board.turn
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    if board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_C:
        return
    for move in context.query(moves_by(chess.QUEEN, capture=False, to_mask=second & chess.BB_FILE_C)):
        if not board.attackers_mask(not us, move.from_square) & board.bishops or context.captures_on_landing(move):
            continue
        targets = context.child(move).attacks_mask(move.to_square)
        pawns = targets & board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_C
        if pawns and targets & board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_D:
            yield Explanation(move, "queen_leaves_bishop_attack_for_c_file_defending_d_pawn",
                              ("The queen escapes a bishop, preserves cover for the d-pawn"
                               " and attacks the opposing c-pawn on the half-open file.",),
                              bindings=(("pawn", chess.lsb(pawns)),), lines=((move,),))


@rule(when=locked_king_pawns)
def bishop_helps_queen_against_knight(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.BISHOP, capture=False, to_mask=chess.BB_FILE_G)):
        targets = context.child(move).attacks_mask(move.to_square)
        for knight in chess.scan_forward(targets & board.pieces_mask(chess.KNIGHT, not us) & chess.BB_FILE_F):
            if (board.attackers_mask(us, knight) & board.queens & chess.BB_FILE_F
                    and not context.captures_on_landing(move)):
                yield Explanation(move, "bishop_joins_queen_against_f_file_knight",
                                  ("The bishop joins a queen on the f-file in attacking the knight.",),
                                  bindings=(("knight", knight),), lines=((move,),))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_D, target=chess.PAWN, to_mask=CENTER & chess.BB_FILE_E))
def d_pawn_restores_locked_center(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        child = context.child(move)
        guards = child.attackers_mask(us, end)
        if (chess.BB_SQUARES[end] & (chess.BB_RANK_4 if us else chess.BB_RANK_5)
                and board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_E & CENTER
                and guards & board.knights and guards & board.queens
                and child.attackers_mask(not us, end) & board.queens):
            yield Explanation(move, "d_pawn_relocks_center_with_queen_and_knight_behind_capture",
                              ("Capturing with the d-pawn restores the opposed e-pawns."
                               " The knight and queen both back it against the opposing queen.",),
                              lines=((move,),))


@rule(when=locked_king_pawns)
def prepare_queen_bishop_beside_blocking_knight(context):
    board = context.board
    us = board.turn
    bishop, knight = (chess.C1, chess.D2) if us else (chess.C8, chess.D7)
    if (board.piece_at(bishop) != chess.Piece(chess.BISHOP, us)
            or board.piece_at(knight) != chess.Piece(chess.KNIGHT, us)):
        return
    pawn = chess.E5 if us else chess.E4
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_B, capture=False)):
        start, end = move.from_square, move.to_square
        if not (abs(end - start) == 8 and chess.BB_KNIGHT_ATTACKS[knight] & chess.BB_SQUARES[end]
                and chess.square_distance(bishop, start) == 1 and not chess.between(start, pawn) & board.occupied):
            continue
        yield Explanation(move, "b_pawn_frees_bishop_diagonal_to_locked_center_beside_knight",
                          ("With the inner diagonal blocked by a knight, the b-pawn frees the bishop"
                           " to attack the locked e-pawn. The knight protects the b-pawn.",),
                          bindings=(("bishop", bishop), ("pawn", pawn)), lines=((move,),))


def central_post_allows_pawn_chase(context, start):
    for jump in context.query(moves_by(chess.KNIGHT, to_mask=CENTER, capture=False)):
        if jump.from_square != start:
            continue
        child = context.child(jump)
        entries = chess.BB_PAWN_ATTACKS[not child.turn][jump.to_square]
        for chase in child.generate_legal_moves(from_mask=child.pawns, to_mask=entries):
            if not child.is_capture(chase) and not exchange_on(play(child, chase), chase.to_square)[0]:
                yield jump, chase


def return_to_pawn_defense(child, knight, pawn):
    posts = chess.BB_KNIGHT_ATTACKS[pawn]
    for develop in child.generate_legal_moves(from_mask=child.knights & chess.BB_BACKRANKS, to_mask=posts):
        after = play(child, develop)
        if child.is_capture(develop) or exchange_on(after, develop.to_square)[0]:
            continue
        for guard in after.generate_legal_moves(from_mask=chess.BB_SQUARES[knight], to_mask=posts):
            if not after.is_capture(guard) and not exchange_on(play(after, guard), guard.to_square)[0]:
                yield develop, guard


@rule(when=locked_king_pawns)
def reroute_under_pawn_pressure(context):
    board = context.board
    us = board.turn
    pawn = chess.E4 if us else chess.E5
    for move in context.query(moves_by(chess.KNIGHT, capture=False, to_mask=~CENTER)):
        if not board.attackers_mask(not us, move.from_square) & board.pawns:
            continue
        child = context.child(move)
        if exchange_on(child, move.to_square)[0]:
            continue
        for alternative in central_post_allows_pawn_chase(context, move.from_square):
            for defense in return_to_pawn_defense(child, move.to_square, pawn):
                yield Explanation(move, "chased_knight_reroutes_to_defend_locked_pawn",
                                  ("A central jump invites another pawn chase. This route lets the knight"
                                   " defend the locked e-pawn against a developing knight.",),
                                  lines=((move, *defense), alternative))


@rule(when=locked_king_pawns)
def bishop_develops_beyond_pawn_chain(context):
    board = context.board
    us = board.turn
    pawn = chess.E4 if us else chess.E5
    enemy_home = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for move in context.query(moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False)):
        end = move.to_square
        child = context.child(move)
        if not child.attacks_mask(end) & enemy_home & board.pieces_mask(chess.PAWN, not us):
            continue
        support = chess.BB_PAWN_ATTACKS[not us][pawn] & chess.BB_PAWN_ATTACKS[not us][end]
        support &= chess.between(move.from_square, end)
        if not support or exchange_on(child, end)[0]:
            continue
        square = chess.lsb(support)
        if board.piece_at(square - (8 if us else -8)) == chess.Piece(chess.PAWN, us):
            yield Explanation(move, "bishop_develops_beyond_future_support_of_locked_pawn",
                              ("The bishop attacks a home pawn before the pawn that could"
                               " support both it and the locked e-pawn closes the diagonal.",),
                              bindings=(("support", chess.lsb(support)),))


@rule(when=locked_king_pawns)
def reinforce_bishop_and_center(context):
    board = context.board
    us = board.turn
    locked = chess.BB_E4 if us else chess.BB_E5
    for move in context.query(moves_by(chess.PAWN, capture=False, from_mask=chess.BB_FILE_D)):
        targets = chess.BB_PAWN_ATTACKS[us][move.to_square]
        bishops = targets & board.pieces_mask(chess.BISHOP, us)
        if targets & locked and bishops and not context.captures_on_landing(move):
            yield Explanation(move, "pawn_supports_bishop_and_locked_king_pawn_together",
                              ("A short pawn advance supports both the developed bishop and the locked e-pawn.",),
                              bindings=(("bishop", chess.lsb(bishops)),))
