"""Attacks around a blocked g-pawn and an e-pawn supported by the fianchetto."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, EDGE_FILES, moves_by
from ..registry import rule


def attacking_g_pawn(board, color):
    rank = chess.BB_RANK_5 if color else chess.BB_RANK_4
    return board.pieces_mask(chess.PAWN, color) & chess.BB_FILE_G & rank


def own_g_pawn(context):
    return attacking_g_pawn(context.board, context.board.turn)


def rival_g_pawn(context):
    return attacking_g_pawn(context.board, not context.board.turn)


@rule(when=own_g_pawn)
def pieces_back_g_pawn(context):
    board = context.board
    us = board.turn
    pawn = chess.lsb(context.query(own_g_pawn))
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    for move in context.query(moves_by(chess.QUEEN, to_mask=chess.BB_FILE_G, capture=False)):
        start, end = move.from_square, move.to_square
        targets = context.child(move).attacks_mask(end)
        if not targets & chess.BB_SQUARES[pawn] or context.captures_on_landing(move):
            continue
        if (chess.square_distance(pawn, end) == 1 and board.attackers_mask(not us, start) & board.bishops
                and chess.BB_PAWN_ATTACKS[us][pawn] & board.pieces_mask(chess.BISHOP, not us)):
            yield Explanation(move, "queen_escapes_one_bishop_behind_pawn_attacking_another",
                              ("The queen escapes a bishop and supports the pawn attacking the other bishop.",),
                              lines=((move,),))
        if (chess.BB_SQUARES[end] & third and targets & board.pieces_mask(chess.PAWN, not us) & CENTER
                and (chess.BB_SQUARES[start] & EDGE_FILES or board.attackers_mask(not us, start) & board.pawns)
                and chess.BB_KING_ATTACKS[board.king(not us)] & board.pieces_mask(chess.BISHOP, not us)):
            yield Explanation(move, "queen_backs_g_pawn_and_targets_fianchetto_center",
                              ("The queen backs the advanced g-pawn and attacks a central pawn on the diagonal.",),
                              lines=((move,),))
    for move in context.query(moves_by(chess.BISHOP, to_mask=chess.BB_FILE_E, capture=False)):
        targets = context.child(move).attacks_mask(move.to_square)
        if (targets & chess.BB_SQUARES[pawn] and targets & board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_A
                and not context.captures_on_landing(move)):
            yield Explanation(move, "bishop_attacks_a_pawn_while_backing_g_pawn",
                              ("The bishop supports the advanced pawn and attacks the far a-pawn.",),
                              lines=((move,),))
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_H, capture=False)):
        if (abs(move.to_square - move.from_square) == 16 and chess.BB_PAWN_ATTACKS[us][move.to_square] & chess.BB_SQUARES[pawn]
                and board.attackers_mask(us, pawn) & board.knights & CENTER
                and board.attackers_mask(us, move.to_square) & board.queens & chess.BB_RANKS[chess.square_rank(move.to_square)]):
            yield Explanation(move, "queen_backed_h_pawn_reinforces_g_pawn",
                              ("With a central knight guarding the g-pawn, the queen supports h4 or h5 to reinforce it.",),
                              lines=((move,),))


@rule(when=rival_g_pawn)
def challenge_advanced_g_pawn(context):
    board = context.board
    us = board.turn
    pawn = chess.lsb(context.query(rival_g_pawn))
    for move in context.query(moves_by(chess.BISHOP, to_mask=chess.BB_FILE_G, capture=False)):
        end = move.to_square
        if (chess.BB_PAWN_ATTACKS[not us][pawn] & chess.BB_SQUARES[move.from_square]
                and chess.square_distance(end, board.king(us)) == 1
                and context.child(move).attacks_mask(end) & board.pieces_mask(chess.PAWN, us) & CENTER
                and not context.captures_on_landing(move)):
            yield Explanation(move, "chased_bishop_retreats_by_king_defending_center_pawn",
                              ("The bishop evades the g-pawn and defends the center from beside the king.",),
                              lines=((move,),))
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_H, capture=False)):
        if abs(move.to_square - move.from_square) != 16:
            continue
        if chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.QUEEN, not us):
            for reply in context.child(move).generate_legal_ep(from_mask=chess.BB_SQUARES[pawn]):
                after = play(context.child(move), reply)
                target = chess.BB_SQUARES[reply.to_square]
                for back in after.generate_legal_captures(from_mask=after.bishops, to_mask=target):
                    if not any(play(after, back).generate_legal_captures(to_mask=target)):
                        yield Explanation(move, "h_pawn_attacks_queen_with_bishop_answer_to_en_passant",
                                          ("The double push attacks the queen. If the g-pawn takes en passant,"
                                           " the bishop can take it without a recapture."),
                                          lines=((move, reply, back),))


@rule(when=rival_g_pawn)
def break_on_other_flank(context):
    board = context.board
    us = board.turn
    if not board.queens or board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_A:
        return
    pawn = chess.lsb(context.query(rival_g_pawn))
    if board.piece_at(pawn + (-8 if us else 8)) != chess.Piece(chess.PAWN, us):
        return
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_A, capture=False)):
        if abs(move.to_square - move.from_square) != 16:
            continue
        child = context.child(move)
        lines = []
        for take in context.captures_on_landing(move):
            after = play(child, take)
            back = next(after.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square]), None)
            if not back:
                break
            lines.append((move, take, back))
        if len(lines) != len(context.captures_on_landing(move)):
            continue
        step = move.to_square + (8 if us else -8)
        targets = chess.BB_PAWN_ATTACKS[us][step] & board.pieces_mask(chess.PAWN, not us)
        if not board.piece_at(step) and targets:
            yield Explanation(move, "a_pawn_prepares_flank_break_with_g_pawns_locked",
                              ("With the g-pawns locked, the a-pawn prepares to attack a pawn on the other wing.",),
                              bindings=(("target", chess.lsb(targets)),), lines=tuple(lines) or ((move,),))


@rule(when=own_g_pawn)
def doubled_c_pawn_opens_bishop_route(context):
    board = context.board
    us = board.turn
    if (chess.popcount(board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_C) < 2
            or chess.popcount(board.pieces_mask(chess.ROOK, us) & chess.BB_FILE_E) < 2):
        return
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_C, capture=False)):
        start = move.from_square
        if not board.attackers_mask(us, start) & board.bishops:
            continue
        pawns = board.pieces_mask(chess.PAWN, not us) & CENTER
        for pawn in chess.scan_forward(pawns):
            if (chess.BB_DIAG_ATTACKS[start][0] & chess.BB_SQUARES[pawn]
                    and not chess.between(start, pawn) & context.child(move).occupied):
                yield Explanation(move, "front_c_pawn_opens_bishop_route_to_join_doubled_rooks",
                                  ("Moving the front doubled pawn makes room for a bishop attack on the center.",),
                                  bindings=(("pawn", pawn), ("entry", start)), lines=((move,),))


@rule(when=own_g_pawn)
def attack_center_in_front_of_doubled_rooks(context):
    board = context.board
    us = board.turn
    if chess.popcount(board.pieces_mask(chess.ROOK, us) & chess.BB_FILE_E) < 2:
        return
    enemy = board.pieces_mask(chess.PAWN, not us) & CENTER
    for move in context.query(moves_by(chess.BISHOP, to_mask=chess.BB_FILE_C, capture=False)):
        targets = context.child(move).attacks_mask(move.to_square) & enemy
        if targets and not context.captures_on_landing(move):
            yield Explanation(move, "bishop_joins_doubled_rooks_against_central_pawn",
                              ("The bishop adds diagonal pressure to the rooks' attack on a central pawn.",),
                              bindings=(("pawn", chess.lsb(targets)),))
    for move in context.query(moves_by(chess.KNIGHT, from_mask=chess.BB_FILE_F, to_mask=chess.BB_FILE_D, capture=False)):
        if not chess.BB_SQUARES[move.to_square] & (chess.BB_RANK_2 if us else chess.BB_RANK_7):
            continue
        for square in chess.scan_forward(chess.BB_KNIGHT_ATTACKS[move.to_square] & CENTER & chess.BB_FILE_E):
            if (not board.piece_at(square) and board.attackers_mask(us, square) & board.pawns
                    and chess.BB_KNIGHT_ATTACKS[square] & board.pieces_mask(chess.QUEEN, not us)):
                yield Explanation(move, "knight_routes_to_pawn_backed_tempo_on_queen",
                                  ("The knight heads for a pawn-backed central square from which it could attack the queen.",),
                                  bindings=(("entry", square),), lines=((move,),))


@rule(when=rival_g_pawn)
def play_against_knight_in_center(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.PAWN, from_mask=CENTER, capture=False)):
        end = move.to_square
        targets = chess.BB_PAWN_ATTACKS[us][end] & board.occupied_co[not us]
        if (targets & board.pawns and targets & board.knights
                and chess.popcount(board.pieces_mask(chess.ROOK, us) & chess.BB_FILES[chess.square_file(end)]) >= 2
                and board.attackers_mask(us, end) & board.bishops):
            yield Explanation(move, "bishop_and_doubled_rooks_back_pawn_fork",
                              ("The center pawn forks a knight and pawn with a bishop and doubled rooks behind it.",),
                              lines=((move,),))
    for move in context.query(moves_by(chess.QUEEN, capture=False)):
        start, end = move.from_square, move.to_square
        if not (board.attackers_mask(not us, start) & board.knights & CENTER
                and chess.square_file(start) == chess.square_file(end)):
            continue
        defended = context.child(move).attacks_mask(end) & board.occupied_co[us]
        if (defended & board.rooks and defended & board.bishops and not context.captures_on_landing(move)):
            yield Explanation(move, "queen_evades_center_knight_on_file_covering_rook_and_bishop",
                              ("The queen escapes a central knight along its file and covers a rook and bishop.",),
                              lines=((move,),))
    for move in context.query(moves_by(chess.BISHOP, to_mask=chess.BB_FILE_C, capture=False)):
        attacked = context.child(move).attacks_mask(move.to_square) & board.pieces_mask(chess.KNIGHT, not us) & CENTER
        if attacked and not context.captures_on_landing(move):
            yield Explanation(move, "bishop_challenges_blockading_knight_on_long_diagonal",
                              ("The bishop moves onto the long diagonal to pressure the central knight.",),
                              bindings=(("knight", chess.lsb(attacked)),))
