"""Competing over the long diagonal after the king knights develop."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, double_pawn_advances, moves_by
from ..registry import rule


def corner_bishop(board, color, file):
    rank = chess.BB_RANK_2 if color else chess.BB_RANK_7
    return board.pieces_mask(chess.BISHOP, color) & rank & file


def across_diagonal(context):
    board = context.board
    if not board.bishops & (chess.BB_B2 | chess.BB_B7):
        return False
    return any(corner_bishop(board, color, chess.BB_FILE_B)
               and corner_bishop(board, not color, chess.BB_FILE_G) for color in chess.COLORS)


@rule(when=double_pawn_advances)
def seize_center_before_fianchetto(context):
    board = context.board
    us = board.turn
    if board.pawns & CENTER or not board.has_castling_rights(us):
        return
    enemy_third = chess.BB_RANK_6 if us else chess.BB_RANK_3
    enemy = board.occupied_co[not us]
    if not enemy & board.knights & enemy_third & chess.BB_FILE_F:
        return
    for end, move in context.query(double_pawn_advances).items():
        if not (chess.BB_SQUARES[end] & chess.BB_FILE_D and not context.captures_on_landing(move)
                and context.child(move).attackers_mask(us, end) & board.queens & chess.BB_FILE_D):
            continue
        if not board.pieces_mask(chess.KNIGHT, us) & ~chess.BB_BACKRANKS:
            yield Explanation(move, "d_pawn_claims_center_before_knight_development",
                              ("The opponent's king knight controls the e-pawn's advance."
                               " The d-pawn claims the other central square under queen cover.",), lines=((move,),))
        for flank, home in ((chess.BB_FILE_G, chess.BB_FILE_F), (chess.BB_FILE_B, chess.BB_FILE_C)):
            if (enemy & board.pawns & flank & enemy_third and enemy & board.bishops & home & chess.BB_BACKRANKS
                    and board.attackers_mask(us, end) & board.knights):
                yield Explanation(move, "knight_and_queen_back_d_pawn_before_opposing_fianchetto",
                                  ("A knight and queen support a central advance while the other side"
                                   " is still preparing a fianchetto.",), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS & chess.BB_FILE_C,
                     to_mask=chess.BB_FILE_B, capture=False))
def develop_on_opposing_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        knights = context.child(move).attacks_mask(move.to_square) & board.pieces_mask(chess.KNIGHT, not us)
        if knights & chess.BB_FILE_F and not context.captures_on_landing(move):
            yield Explanation(move, "queenside_fianchetto_pressures_opposing_king_knight",
                              ("The bishop develops on the long diagonal with an attack on the opposing knight.",),
                              lines=((move,),))


@rule(when=across_diagonal)
def build_center(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    enemy = board.pieces_mask(chess.PAWN, not us)
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    fourth = chess.BB_RANK_4 if us else chess.BB_RANK_5
    their_e = enemy & CENTER & chess.BB_FILE_E
    king_side = corner_bishop(board, us, chess.BB_FILE_G)
    for move in context.query(moves_by(chess.PAWN, capture=False)):
        end = move.to_square
        landing = chess.BB_SQUARES[end]
        if (king_side and own & third & chess.BB_FILE_D and landing & fourth
                and abs(end - move.from_square) == 16):
            if (landing & chess.BB_FILE_E and board.attackers_mask(not us, end) & board.bishops
                    and board.attackers_mask(not us, end) & board.knights):
                yield Explanation(move, "d_pawn_supports_e_pawn_between_fianchetto_bishops",
                                  ("The d-pawn supports a central advance onto the diagonal"
                                   " attacked by the opposing bishop and knight.",), lines=((move,),))
            if (landing & chess.BB_FILE_C and own & fourth & chess.BB_FILE_E
                    and enemy & chess.BB_FILE_D & (chess.BB_RANK_6 if us else chess.BB_RANK_3)):
                yield Explanation(move, "c_and_e_pawns_control_d_file_between_fianchettos",
                                  ("The c-pawn joins the e-pawn in controlling the opposing d-pawn's advance.",),
                                  lines=((move,),))
        if not king_side and landing & third and not context.captures_on_landing(move):
            if (landing & chess.BB_FILE_G and not board.pawns & CENTER and own & fourth & chess.BB_FILE_C
                    and own & third & chess.BB_FILE_B and board.pieces_mask(chess.BISHOP, us) & chess.BB_FILE_F):
                yield Explanation(move, "prepare_second_fianchetto_with_c_pawn_advanced",
                                  ("The c-pawn controls a central square while the g-pawn makes room"
                                   " to develop the second bishop on a long diagonal.",), lines=((move,),))
            if not (landing & chess.BB_FILE_D and their_e):
                continue
            advance = chess.lsb(their_e) + (-8 if us else 8)
            if (chess.BB_PAWN_ATTACKS[us][end] & chess.BB_SQUARES[advance]
                    and chess.BB_PAWN_ATTACKS[not us][advance] & board.pieces_mask(chess.KNIGHT, us)):
                yield Explanation(move, "d_pawn_holds_back_e_pawn_attacking_knight_after_fianchetto",
                                  ("The d-pawn guards the square where an e-pawn advance would attack the knight.",),
                                  lines=((move,),))
        if (king_side and landing & CENTER & chess.BB_FILE_D and chess.BB_SQUARES[move.from_square] & third
                and own & fourth & chess.BB_FILE_C and own & fourth & chess.BB_FILE_E
                and board.pieces_mask(chess.KNIGHT, us) & third & chess.BB_FILE_C):
            yield Explanation(move, "complete_three_pawn_center_with_queenside_knight_developed",
                              ("With the queen knight guarding e4 or e5, the d-pawn advances"
                               " to join its two neighbors.",), lines=((move,),))


@rule(when=across_diagonal)
def develop_behind_c_pawns(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    if board.has_castling_rights(us):
        return
    if not (own & chess.BB_FILE_C & (chess.BB_RANK_4 if us else chess.BB_RANK_5)
            and board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_C & (chess.BB_RANK_5 if us else chess.BB_RANK_4)):
        return
    for move in context.query(moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS,
                                       to_mask=chess.BB_FILE_C, capture=False)):
        if ((chess.BB_KNIGHT_ATTACKS[move.to_square] & CENTER).bit_count() == 2
                and not context.captures_on_landing(move)):
            yield Explanation(move, "queen_knight_develops_behind_opposed_c_pawns",
                              ("The knight develops behind the c-pawn, taking control of two central squares.",),
                              lines=((move,),))


@rule(when=across_diagonal)
def open_long_diagonal(context):
    board = context.board
    us = board.turn
    own = corner_bishop(board, us, chess.BB_FILE_G)
    other = corner_bishop(board, not us, chess.BB_FILE_B)
    if not (own and other):
        return
    trade = chess.Move(chess.lsb(other), chess.lsb(own))
    for move in context.query(moves_by(chess.PAWN, from_mask=CENTER, to_mask=CENTER, capture=False)):
        if not chess.between(trade.from_square, trade.to_square) & chess.BB_SQUARES[move.from_square]:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.PAWN:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.knights, to_mask=chess.BB_SQUARES[move.to_square]):
                if play(after, back).is_legal(trade):
                    yield Explanation(move, "center_advance_allows_trade_of_fianchetto_bishop",
                                      ("After the pawn exchange the knight recapture clears the long diagonal."
                                       " The opposing bishop can then take the bishop beside the king.",),
                                      lines=((move, take, back, trade),))


@rule(when=across_diagonal)
def premature_d_pawn_break(context):
    board = context.board
    us = board.turn
    if not corner_bishop(board, us, chess.BB_FILE_B):
        return
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_D, to_mask=CENTER, capture=False)):
        start, end = move.from_square, move.to_square
        if abs(end - start) != 8:
            continue
        child = context.child(move)
        for reply in child.generate_legal_moves(from_mask=board.pawns & CENTER, to_mask=CENTER):
            if (not child.is_capture(reply) and chess.BB_PAWN_ATTACKS[us][start] & chess.BB_SQUARES[reply.to_square]
                    and chess.BB_PAWN_ATTACKS[not us][reply.to_square] & board.pieces_mask(chess.KNIGHT, us)):
                yield Explanation(move, "d_pawn_break_allows_e_pawn_to_chase_knight",
                                  ("The d-pawn gives up control of the e-pawn's next square,"
                                   " allowing the e-pawn to advance with tempo on the knight.",),
                                  lines=((move, reply),))


@rule(when=across_diagonal)
def reinforce_center_with_rook(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.ROOK, from_mask=chess.BB_FILE_F, to_mask=chess.BB_FILE_E,
                                       capture=False)):
        pawns = context.child(move).attacks_mask(move.to_square) & board.pieces_mask(chess.PAWN, us) & CENTER
        for pawn in chess.scan_forward(pawns):
            attack = board.attackers_mask(not us, pawn)
            if attack & board.knights and attack & corner_bishop(board, not us, chess.BB_FILE_B):
                yield Explanation(move, "castled_rook_backs_pawn_on_fianchetto_diagonal",
                                  ("The rook guards the center pawn against both a knight and the fianchetto bishop.",),
                                  bindings=(("pawn", pawn),), lines=((move,),))


@rule(when=across_diagonal)
def second_diagonal(context):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    own = board.pieces_mask(chess.PAWN, us)
    if not (corner_bishop(board, us, chess.BB_FILE_G)
            and board.pieces_mask(chess.BISHOP, us) & chess.BB_BACKRANKS & chess.BB_FILE_C):
        return
    if not (own & CENTER & chess.BB_FILE_E and own & third & chess.BB_FILE_D):
        return
    for move in context.query(moves_by(chess.PAWN, to_mask=third & chess.BB_FILE_B, capture=False)):
        target = move.from_square
        enemy_knights = board.pieces_mask(chess.KNIGHT, not us)
        if (chess.BB_DIAG_ATTACKS[target][0] & enemy_knights
                and any(not chess.between(target, k) & board.occupied
                        for k in chess.scan_forward(chess.BB_DIAG_ATTACKS[target][0] & enemy_knights))):
            yield Explanation(move, "prepare_second_fianchetto_aimed_at_knight",
                              ("The e-pawn holds the center with d-pawn support. The b-pawn"
                               " clears a diagonal from the queen bishop's next post to an enemy knight.",))


@rule(when=across_diagonal)
def queen_behind_pawn_chain(context):
    board = context.board
    us = board.turn
    if not corner_bishop(board, us, chess.BB_FILE_B):
        return
    own = board.pieces_mask(chess.PAWN, us)
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    if not own & third & chess.BB_FILE_D:
        return
    for move in context.query(moves_by(chess.QUEEN, from_mask=chess.BB_BACKRANKS,
                                       to_mask=second & chess.BB_FILE_C, capture=False)):
        guard = context.child(move).attacks_mask(move.to_square) & own
        if guard & chess.BB_FILE_C and guard & chess.BB_FILE_D and guard & chess.BB_FILE_B:
            yield Explanation(move, "queen_backs_three_pawns_beside_fianchetto",
                              ("The queen supports the b-, c- and d-pawns together from the second rank.",))


@rule(when=across_diagonal)
def advance_beside_c_pawn(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    if not (corner_bishop(board, us, chess.BB_FILE_B)
            and corner_bishop(board, not us, chess.BB_FILE_B)):
        return
    fourth = chess.BB_RANK_4 if us else chess.BB_RANK_5
    for move in context.query(moves_by(chess.PAWN, to_mask=fourth & chess.BB_FILE_B, capture=False)):
        end = move.to_square
        if not (own & fourth & chess.BB_FILE_C) or context.captures_on_landing(move):
            continue
        yield Explanation(move, "expand_beside_c_pawn_in_front_of_fianchetto",
                          ("The b-pawn advances safely alongside the c-pawn between the opposing"
                           " fianchetto bishops.",), lines=((move,),))
