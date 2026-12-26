"""Development behind opposing c-pawns and the ensuing b-file breaks."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, double_pawn_advances, moves_by
from ..registry import rule
from .english import facing_c_pawns, matching_queen_knights


def locked_wing(context):
    return context.query(facing_c_pawns) and not context.board.pawns & CENTER


@rule(when=locked_wing)
def develop_behind_closed_file(context):
    board = context.board
    us = board.turn
    if not board.has_kingside_castling_rights(us):
        return
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    own = board.occupied_co[us]
    enemy = board.occupied_co[not us]
    other_third = chess.BB_RANK_6 if us else chess.BB_RANK_3
    if (own & board.bishops & home & chess.BB_FILE_F and
            enemy & board.pawns & other_third & chess.BB_FILE_G):
        for move in context.query(moves_by(chess.PAWN, to_mask=third & chess.BB_FILE_G, capture=False)):
            if not context.captures_on_landing(move):
                yield Explanation(move, "match_kingside_fianchetto_with_opposed_c_pawns",
                                  ("The c-pawns face each other. The g-pawn makes room for a fianchetto"
                                   " in answer to the opponent's g-pawn advance.",))
    for move in context.query(moves_by(chess.KNIGHT, from_mask=home, to_mask=third, capture=False)):
        end = chess.BB_SQUARES[move.to_square]
        if context.captures_on_landing(move):
            continue
        if end & chess.BB_FILE_C and not own & board.pawns & third & chess.BB_FILE_G:
            yield Explanation(move, "knight_develops_behind_blocked_c_pawn_before_fianchetto",
                              ("The knight backs the e-pawn advance and reinforces the c-pawn's grip"
                               " on the opposing d-pawn break.",))
        if end & chess.BB_FILE_F and own & board.pawns & third & chess.BB_FILE_G:
            central = chess.BB_KNIGHT_ATTACKS[move.to_square] & CENTER & chess.BB_FILE_D
            if central and board.attackers_mask(not us, chess.lsb(central)) & board.pawns:
                yield Explanation(move, "fianchetto_knight_reinforces_contested_d_pawn_break",
                                  ("The g-pawn is advanced. The king knight develops where it can"
                                   " take back after the opposing c-pawn captures in the center.",),
                                  bindings=(("break", chess.lsb(central)),))
                if (own & board.knights & home & chess.BB_FILE_B
                        and board.attackers_mask(not us, chess.lsb(central)) & board.knights):
                    yield Explanation(move, "king_knight_first_against_double_control_of_d_pawn_break",
                                      ("The king knight can contest the d-pawn break already controlled by"
                                       " a knight and pawn. The queen knight can still develop behind the c-pawn.",))


@rule(when=locked_wing)
def flexible_center(context):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    fianchetto = board.pieces_mask(chess.BISHOP, us) & chess.BB_FILE_G & second
    if not fianchetto:
        return
    for move in context.query(moves_by(chess.PAWN, to_mask=third, capture=False)):
        dest = chess.BB_SQUARES[move.to_square]
        if dest & chess.BB_FILE_E and chess.BB_SQUARES[move.from_square] & second:
            for knight in chess.scan_forward(board.attackers_mask(us, move.from_square) & board.knights
                                              & chess.BB_BACKRANKS):
                develop = chess.Move(knight, move.from_square)
                child = context.child(move)
                if child.is_check() or not play(child, chess.Move.null()).is_legal(develop):
                    continue
                if chess.BB_KNIGHT_ATTACKS[move.from_square] & CENTER & chess.BB_FILE_D:
                    yield Explanation(move, "e_pawn_frees_knight_without_blocking_long_diagonal",
                                      ("The king knight can develop onto the vacated square and support"
                                       " the d-pawn break without screening the fianchetto bishop.",),
                                      bindings=(("knight", knight), ("route", move.from_square)))
                    bishop = chess.lsb(fianchetto)
                    enemy_knights = board.pieces_mask(chess.KNIGHT, not us)
                    on_diagonal = board.attacks_mask(bishop) & enemy_knights
                    target = supported_flank_break(board, not us)
                    if (on_diagonal and target is not None
                            and (board.attackers_mask(us, target) & board.pawns).bit_count() == 1
                            and board.attackers_mask(not us, chess.lsb(on_diagonal)) & board.pawns & chess.BB_FILE_B):
                        yield Explanation(move, "keep_bishop_on_knight_during_opposing_b_pawn_break",
                                          ("The alternate knight route leaves the bishop aimed at the enemy knight"
                                           " while its supporting b-pawn is poised to advance.",),
                                          bindings=(("target", chess.lsb(on_diagonal)),))
        elif dest & chess.BB_FILE_D:
            c_pawn = chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_C
            if not c_pawn:
                continue
            if not board.has_kingside_castling_rights(us) or board.pieces_mask(chess.ROOK, us) & chess.BB_FILE_B:
                yield Explanation(move, "support_c_pawn_before_queenside_play",
                                  ("The short d-pawn step reinforces the c-pawn while keeping the c-file locked.",),
                                  bindings=(("pawn", chess.lsb(c_pawn)),))


@rule(when=locked_wing)
def bishop_eyes_c_pawn(context):
    board = context.board
    us = board.turn
    pawns = board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_C
    for move in context.query(moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False)):
        end = move.to_square
        child = context.child(move)
        targets = child.attacks_mask(end) & pawns
        if not targets or context.captures_on_landing(move):
            continue
        for pawn in chess.scan_forward(targets):
            if board.attackers_mask(not us, pawn) & (board.pawns | board.knights):
                continue
            between = chess.between(end, pawn) & CENTER
            if between:
                yield Explanation(move, "bishop_attacks_c_pawn_across_central_break",
                                  ("The bishop develops against the opposing c-pawn."
                                   " A defensive pawn move lets the bishop back the central break.",),
                                  bindings=(("target", pawn), ("break", chess.lsb(between))))


def supported_flank_break(board, us):
    """The c-pawn can take a b-pawn double step, and the a-pawn can recapture."""
    target = chess.B4 if us else chess.B5
    source = chess.B2 if us else chess.B7
    if board.piece_at(source) != chess.Piece(chess.PAWN, us):
        return
    if (chess.between(source, target) | chess.BB_SQUARES[target]) & board.occupied:
        return
    edge = board.attackers_mask(us, target) & board.pawns & chess.BB_FILE_A
    flank = board.attackers_mask(not us, target) & board.pawns & chess.BB_FILE_C
    if edge and flank:
        return target


@rule(when=locked_wing)
def prepare_b_pawn_exchanges(context):
    board = context.board
    us = board.turn
    target = supported_flank_break(board, us)
    if target is None:
        return
    for move in context.query(moves_by(chess.ROOK, from_mask=chess.BB_FILE_A,
                                       to_mask=chess.BB_FILE_B & chess.BB_BACKRANKS, capture=False)):
        child = context.child(move)
        if child.is_check() or context.captures_on_landing(move):
            continue
        turn = play(child, chess.Move.null())
        advance = chess.Move(chess.B2 if us else chess.B7, target)
        if not turn.is_legal(advance):
            continue
        pushed = play(turn, advance)
        mask = chess.BB_SQUARES[target]
        for take in pushed.generate_legal_captures(from_mask=board.pawns & chess.BB_FILE_C, to_mask=mask):
            after = play(pushed, take)
            for back in after.generate_legal_captures(from_mask=board.pawns & chess.BB_FILE_A, to_mask=mask):
                exchanged = play(after, back)
                if exchanged.attackers_mask(us, target) & chess.BB_SQUARES[move.to_square]:
                    yield Explanation(move, "rook_backs_a_pawn_after_b_file_exchange",
                                      ("The rook steps behind the b-pawn. After the double push,"
                                       " a c-pawn capture and an a-pawn recapture it guards the new pawn.",),
                                      bindings=(("break", target), ("recapture_from", back.from_square)))
    for move in context.query(moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS,
                                       to_mask=chess.BB_FILE_D, capture=False)):
        end = move.to_square
        knight = board.pieces_mask(chess.KNIGHT, us) & chess.between(end, target)
        if knight and context.child(move).attacks_mask(end) & knight and not context.captures_on_landing(move):
            yield Explanation(move, "bishop_backs_knight_in_front_of_b_file_break",
                              ("The bishop develops behind the knight beside the b-pawn."
                               " The knight can clear the diagonal to the break square.",),
                              bindings=(("knight", chess.lsb(knight)), ("break", target)))


@rule(when=locked_wing)
def restrain_queenside(context):
    board = context.board
    us = board.turn
    target = supported_flank_break(board, not us)
    if target is None or not matching_queen_knights(board):
        return
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_A, capture=False)):
        if not board.attacks_mask(move.from_square) & chess.BB_SQUARES[target]:
            continue
        front = move.to_square + (8 if us else -8)
        if (board.piece_at(front) == chess.Piece(chess.PAWN, not us)
                and board.attackers_mask(us, move.from_square) & board.rooks
                and not exchange_on(context.child(move), move.to_square)[0]):
            child = context.child(move)
            lines = []
            for take in context.captures_on_landing(move):
                after = play(child, take)
                for back in after.generate_legal_captures(from_mask=after.rooks, to_mask=chess.BB_SQUARES[move.to_square]):
                    lines.append((move, take, back))
            yield Explanation(move, "rook_backed_edge_pawn_fixes_flank_and_controls_b_file_entry",
                              ("The rook-backed pawn fixes the opposing edge pawn in place."
                               " It controls the single step of the adjacent b-pawn.",),
                              bindings=(("fixed", front),), lines=tuple(lines))
    own_break = chess.B4 if us else chess.B5
    if not (board.pieces_mask(chess.ROOK, us) & chess.BB_FILE_B
            and own_break in context.query(double_pawn_advances)):
        return
    for move in context.query(moves_by(chess.KNIGHT, to_mask=chess.BB_BACKRANKS, capture=False)):
        end = move.to_square
        posts = chess.BB_KNIGHT_ATTACKS[end] & chess.BB_KNIGHT_ATTACKS[own_break] & ~board.occupied
        for post in chess.scan_forward(posts & chess.BB_FILE_C):
            child = context.child(move)
            if (board.attackers_mask(us, post) & board.queens and not context.captures_on_landing(move)
                    and not child.is_check() and play(child, chess.Move.null()).is_legal(chess.Move(end, post))):
                yield Explanation(move, "knight_routes_to_cover_rook_backed_b_pawn_break",
                                  ("The knight retreats to reach a queen-covered post."
                                   " From there it can reinforce the b-file advance in front of the rook.",),
                                  bindings=(("post", post), ("break", own_break)))
