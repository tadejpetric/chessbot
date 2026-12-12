"""Center breaks and queenside exchanges with opposing c-pawns."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, double_pawn_advances, moves_by
from ..registry import rule


def facing_c_pawns(context):
    board = context.board
    return (board.pieces_mask(chess.PAWN, chess.WHITE) & chess.BB_C4
            and board.pieces_mask(chess.PAWN, chess.BLACK) & chess.BB_C5)


def matching_queen_knights(board):
    return (board.pieces_mask(chess.KNIGHT, chess.WHITE) & chess.BB_C3
            and board.pieces_mask(chess.KNIGHT, chess.BLACK) & chess.BB_C6)


@rule(when=double_pawn_advances)
def answer_flank_advance_in_center(context):
    board = context.board
    us = board.turn
    c_pawn, d_center, e_center = ((chess.C5, chess.D4, chess.E4) if us
                                  else (chess.C4, chess.D5, chess.E5))
    if (board.pawns & CENTER or not board.has_kingside_castling_rights(us)
            or board.piece_at(c_pawn) != chess.Piece(chess.PAWN, not us)):
        return
    step = context.query(double_pawn_advances).get(e_center)
    if not step or context.captures_on_landing(step):
        return
    bishop = board.pieces_mask(chess.BISHOP, us) & chess.BB_FILE_F & chess.BB_BACKRANKS
    if bishop and board.attackers_mask(us, step.from_square) & bishop:
        yield Explanation(step, "e_pawn_claims_center_beside_square_controlled_by_c_pawn",
                          ("The opposing c-pawn controls the d-pawn's advance. The e-pawn takes"
                           " the other central square and releases the king bishop.",),
                          bindings=(("pawn", c_pawn), ("controlled", d_center)), lines=((step,),))


@rule(when=facing_c_pawns)
def develop_around_c_pawns(context):
    board = context.board
    us = board.turn
    if board.pawns & CENTER or not board.has_kingside_castling_rights(us):
        return
    own, other = (chess.C3, chess.C6) if us else (chess.C6, chess.C3)
    if board.piece_at(own) != chess.Piece(chess.KNIGHT, us):
        return
    if board.piece_at(other) != chess.Piece(chess.KNIGHT, not us):
        for move in context.query(moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS & chess.BB_FILE_G,
                                          to_mask=chess.BB_FILE_F, capture=False)):
            if not context.captures_on_landing(move):
                yield Explanation(move, "king_knight_backs_d_pawn_break_with_c_pawns_locked",
                                  ("The second knight develops to support the d-pawn break"
                                   " before the opposing queen knight can contest it.",), lines=((move,),))
        return
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    enemy_third = chess.BB_RANK_6 if us else chess.BB_RANK_3
    if not board.pieces_mask(chess.KNIGHT, not us) & enemy_third & chess.BB_FILE_F:
        return
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_G, to_mask=third, capture=False)):
        if (board.pieces_mask(chess.BISHOP, us) & chess.BB_BACKRANKS & chess.BB_FILE_F
                and not board.pieces_mask(chess.PAWN, not us) & enemy_third & chess.BB_FILE_G):
            yield Explanation(move, "prepare_fianchetto_opposite_queen_knight_behind_c_pawn",
                              ("With both queen knights behind their c-pawns, the g-pawn"
                               " clears the long diagonal for the king bishop.",), lines=((move,),))
    if not board.pieces_mask(chess.PAWN, us) & third & chess.BB_FILE_G:
        return
    enemy_bishop = chess.G7 if us else chess.G2
    if board.piece_at(enemy_bishop) != chess.Piece(chess.BISHOP, not us):
        return
    if (board.has_kingside_castling_rights(not us)
            and board.pieces_mask(chess.BISHOP, us) & chess.BB_FILE_G & (chess.BB_RANK_2 if us else chess.BB_RANK_7)):
        return
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_D, to_mask=third, capture=False)):
        if not context.captures_on_landing(move):
            yield Explanation(move, "support_c_pawn_while_behind_in_fianchetto_development",
                              ("The opponent has completed the fianchetto and is a step ahead in development."
                               " The d-pawn backs the c-pawn without opening the long diagonal.",),
                              bindings=(("bishop", enemy_bishop),), lines=((move,),))


@rule(when=facing_c_pawns)
def prepare_queen_wing_break(context):
    board = context.board
    us = board.turn
    if not matching_queen_knights(board):
        return
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    if not (board.pieces_mask(chess.PAWN, us) & third & chess.BB_FILE_D
            and board.pieces_mask(chess.PAWN, us) & second & chess.BB_FILE_B):
        return
    target = chess.B4 if us else chess.B5
    attackers = board.attackers_mask(not us, target)
    if attackers & board.pawns and attackers & board.knights:
        for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_A, to_mask=third, capture=False)):
            if not context.captures_on_landing(move):
                yield Explanation(move, "a_pawn_prepares_b_pawn_break_against_knight_and_c_pawn",
                                  ("The a-pawn prepares to recapture on the b-pawn's advance square,"
                                   " controlled by both the opposing c-pawn and knight.",),
                                  bindings=(("break", target),), lines=((move,),))
    rook, pawn = (chess.B8, chess.D6) if us else (chess.B1, chess.D3)
    a_pawn = chess.A6 if us else chess.A3
    if (board.piece_at(a_pawn) != chess.Piece(chess.PAWN, not us)
            or board.piece_at(rook) != chess.Piece(chess.ROOK, not us)
            or board.piece_at(pawn) != chess.Piece(chess.PAWN, not us)):
        return
    for move in context.query(moves_by(chess.BISHOP, from_mask=chess.BB_FILE_C & chess.BB_BACKRANKS,
                                      to_mask=chess.BB_FILE_F, capture=False)):
        end = move.to_square
        if (chess.between(end, rook) & board.occupied == chess.BB_SQUARES[pawn]
                and board.attackers_mask(us, end) & board.pawns and not context.captures_on_landing(move)):
            yield Explanation(move, "bishop_develops_against_d_pawn_screening_b_file_rook",
                              ("The opponent has both a rook and an a-pawn ready for the b-pawn break."
                               " The bishop attacks the d-pawn in front of that rook on the diagonal.",),
                              bindings=(("pawn", pawn), ("rook", rook)), lines=((move,),))


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN, to_mask=chess.BB_FILE_B))
def exchange_b_pawns_with_knights(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        child = context.child(move)
        if chess.BB_SQUARES[move.from_square] & chess.BB_FILE_C:
            targets = child.attacks_mask(end) & board.pieces_mask(chess.KNIGHT, not us)
            if targets and board.attackers_mask(us, end) & board.knights:
                for back in context.captures_on_landing(move):
                    if chess.BB_SQUARES[back.from_square] & board.pawns & chess.BB_FILE_A:
                        yield Explanation(move, "knight_backed_c_pawn_takes_b_pawn_attacking_knight",
                                          ("The c-pawn takes on the b-file under knight cover. It attacks"
                                           " a knight and invites the a-pawn to recapture.",),
                                          bindings=(("knight", chess.lsb(targets)),), lines=((move, back),))
        elif chess.BB_SQUARES[move.from_square] & chess.BB_FILE_A:
            targets = board.attacks_mask(end) & board.pieces_mask(chess.KNIGHT, us)
            if not targets:
                continue
            for take in context.captures_on_landing(move):
                if board.piece_type_at(take.from_square) != chess.KNIGHT:
                    continue
                after = play(child, take)
                for back in after.generate_legal_captures(from_mask=after.rooks, to_mask=chess.BB_SQUARES[end]):
                    yield Explanation(move, "a_pawn_takes_knight_attacker_with_b_file_rook_behind",
                                      ("The a-pawn removes the pawn attacking a knight. The b-file rook"
                                       " can take the opposing knight if it captures the new pawn.",),
                                      bindings=(("knight", chess.lsb(targets)),), lines=((move, take, back),))


def blocked_b_pawns_and_open_c_file(context):
    board = context.board
    return (board.pieces_mask(chess.PAWN, chess.WHITE) & chess.BB_B4
            and board.pieces_mask(chess.PAWN, chess.BLACK) & chess.BB_B5
            and not board.pawns & chess.BB_FILE_C)


@rule(when=blocked_b_pawns_and_open_c_file)
def develop_after_queenside_exchanges(context):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    base = chess.BB_RANK_1 if us else chess.BB_RANK_8
    if not board.pieces_mask(chess.ROOK, us) & base & chess.BB_FILE_B:
        return
    if matching_queen_knights(board):
        center = chess.D4 if us else chess.D5
        for move in context.query(moves_by(chess.BISHOP, from_mask=base & chess.BB_FILE_C,
                                          to_mask=third & chess.BB_FILE_E, capture=False)):
            guards = board.attackers_mask(us, move.to_square) & board.pawns
            if (guards and board.attackers_mask(not us, center) & board.knights
                    and not context.captures_on_landing(move)):
                yield Explanation(move, "bishop_develops_covering_knight_entry_beside_open_c_file",
                                  ("After the queenside exchanges the bishop develops under pawn cover,"
                                   " clearing the c-file for a rook and contesting the central knight entry.",),
                                  bindings=(("entry", center),), lines=((move,),))
    diagonal = chess.H6 if us else chess.H3
    for move in context.query(moves_by(chess.QUEEN, from_mask=base & chess.BB_FILE_D,
                                      to_mask=base & chess.BB_FILE_C, capture=False)):
        screen = chess.between(move.to_square, diagonal) & board.occupied
        if (chess.square_distance(diagonal, board.king(not us)) <= 2
                and screen.bit_count() == 1 and screen & board.pieces_mask(chess.BISHOP, us) & chess.BB_FILE_D
                and not context.captures_on_landing(move)):
            yield Explanation(move, "queen_joins_rook_on_c_file_backing_bishop_diagonal_to_king",
                              ("The queen steps beside the rook onto the open c-file and backs"
                               " the bishop's diagonal to the h-file beside the king.",),
                              bindings=(("bishop", chess.lsb(screen)), ("entry", diagonal)), lines=((move,),))
    for move in context.query(moves_by(chess.KNIGHT, from_mask=base & chess.BB_FILE_E,
                                      to_mask=chess.BB_FILE_C, capture=False)):
        targets = chess.BB_KNIGHT_ATTACKS[move.to_square] & board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_B
        if targets and board.attackers_mask(us, move.to_square) & board.queens and not context.captures_on_landing(move):
            yield Explanation(move, "knight_redeploys_to_open_c_file_guarding_blocked_b_pawn",
                              ("The knight leaves the back rank for a queen-covered square,"
                               " defending the blocked b-pawn and controlling the d-pawn break.",),
                              bindings=(("pawn", chess.lsb(targets)),), lines=((move,),))


@rule(when=blocked_b_pawns_and_open_c_file)
def rook_occupies_c_file(context):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for move in context.query(moves_by(chess.ROOK, from_mask=chess.BB_BACKRANKS & chess.BB_FILE_B,
                                      to_mask=chess.BB_FILE_C, capture=False)):
        end = move.to_square
        child = context.child(move)
        if not (child.attackers_mask(us, end) & board.queens and not context.captures_on_landing(move)):
            continue
        targets = child.attacks_mask(end) & chess.BB_FILE_C & seventh
        for entry in chess.scan_forward(targets & ~child.occupied):
            if child.attackers_mask(not us, entry) & board.pawns:
                continue
            queens = child.pieces_mask(chess.QUEEN, not us) & chess.BB_RANKS[chess.square_rank(entry)]
            if any(not chess.between(entry, queen) & child.occupied for queen in chess.scan_forward(queens)):
                yield Explanation(move, "rook_leaves_blocked_b_file_with_seventh_rank_tempo_on_queen",
                                  ("The rook steps onto the open c-file. Its entry on the seventh rank"
                                   " would attack the queen.",), bindings=(("entry", entry),), lines=((move,),))


def rook_outposts(board):
    """A rook can enter the gap between two pawns under double pawn cover."""
    us = board.turn
    fifth = chess.BB_RANK_5 if us else chess.BB_RANK_4
    for move in board.generate_legal_moves(from_mask=board.rooks & chess.BB_FILE_C,
                                           to_mask=fifth & chess.BB_FILE_C & ~board.occupied):
        end = move.to_square
        if (board.attackers_mask(us, end) & board.pawns).bit_count() != 2:
            continue
        targets = chess.BB_KING_ATTACKS[end] & fifth & board.pieces_mask(chess.PAWN, not us)
        if targets.bit_count() == 2:
            yield move, targets


@rule(when=blocked_b_pawns_and_open_c_file)
def rook_between_central_and_b_pawns(context):
    board = context.board
    us = board.turn
    for move, targets in rook_outposts(board):
        if not context.captures_on_landing(move):
            yield Explanation(move, "rook_joins_double_pawn_outpost_between_b_and_d_pawns",
                              ("The rook steps between the opposing b- and d-pawns, attacking both"
                               " with support from its own b- and d-pawns.",),
                              bindings=(("left", chess.lsb(targets)), ("right", chess.msb(targets))), lines=((move,),))
    if not board.pieces_mask(chess.ROOK, not us) & chess.BB_FILE_C:
        return
    for move in context.query(moves_by(chess.BISHOP, capture=False)):
        end = move.to_square
        if not board.attackers_mask(us, end) & board.queens or context.captures_on_landing(move):
            continue
        child = context.child(move)
        for rook, _ in rook_outposts(child):
            if board.attackers_mask(us, rook.to_square) & board.bishops:
                continue
            take = chess.Move(end, rook.to_square)
            if play(child, rook).is_legal(take):
                yield Explanation(move, "bishop_prevents_rook_entry_between_b_and_d_pawns",
                                  ("The queen-backed bishop covers the gap between the b- and d-pawns."
                                   " It can take the rook if it enters there.",), lines=((move, rook, take),))
