"""Attacking with an f-rook even when an enemy queen pins it to the king."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


def exposed_f_rook(board, color):
    """Rook on the king's bishop pawn square, looking at the opposing f-pawn."""
    rook, pawn = (chess.F2, chess.F7) if color else (chess.F7, chess.F2)
    if (board.piece_at(rook) == chess.Piece(chess.ROOK, color)
            and board.piece_at(pawn) == chess.Piece(chess.PAWN, not color)
            and not board.occupied & chess.between(rook, pawn)):
        return rook, pawn


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_joins_f_rook(context, moves):
    board = context.board
    us = board.turn
    pair = exposed_f_rook(board, us)
    if not pair:
        return
    rook, pawn = pair
    for move in moves:
        end = move.to_square
        child = context.child(move)
        if (pawn in child.attacks(end) and pawn not in board.attacks(move.from_square)
                and board.is_pinned(us, rook) and not context.captures_on_landing(move)):
            yield Explanation(move, "bishop_joins_pinned_rook_against_f_pawn",
                              ("The bishop joins the pinned rook's pressure on the f-pawn.",),
                              bindings=(("rook", rook), ("pawn", pawn)))
        if (board.attackers_mask(not us, move.from_square) & board.queens
                and child.attacks_mask(end) & board.pieces_mask(chess.QUEEN, us)
                and not context.captures_on_landing(move)):
            yield Explanation(move, "bishop_escapes_queen_to_back_queen_beside_open_f_file",
                              ("The attacked bishop retreats to defend its own queen beside the open f-file.",),
                              bindings=(("rook", rook),))


@rule()
def defend_f_file_by_castling(context):
    board = context.board
    us = board.turn
    for move in board.generate_castling_moves():
        if not board.is_kingside_castling(move):
            continue
        if pair := exposed_f_rook(board, not us):
            rook, pawn = pair
            yield Explanation(move, "castle_to_cover_f_pawn_against_forward_rook",
                              ("Castling adds rook cover to the pawn facing the opposing f-rook.",),
                              bindings=(("pawn", pawn), ("enemy_rook", rook)))


@rule(moves=moves_by(chess.PAWN, capture=False, from_mask=chess.BB_FILE_D))
def d_pawn_defends_queen_target(context, moves):
    board = context.board
    us = board.turn
    if not exposed_f_rook(board, not us):
        return
    for move in moves:
        end = move.to_square
        targets = chess.BB_PAWN_ATTACKS[us][end] & CENTER & board.pieces_mask(chess.PAWN, us)
        for pawn in chess.scan_forward(targets):
            if board.attackers_mask(not us, pawn) & board.queens and not board.is_attacked_by(us, pawn):
                yield Explanation(move, "d_pawn_defends_loose_center_against_queen_with_f_rook_opposed",
                                  ("The d-pawn guards the loose central pawn attacked by the queen.",),
                                  bindings=(("pawn", pawn),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_pins_or_unpins_f_rook(context, moves):
    board = context.board
    us = board.turn
    pair = exposed_f_rook(board, not us)
    if not pair:
        return
    rook, pawn = pair
    for move in moves:
        end = move.to_square
        child = context.child(move)
        if context.captures_on_landing(move):
            continue
        attacks = child.attacks_mask(end)
        if (not board.is_pinned(not us, rook) and child.is_pinned(not us, rook)
                and attacks & board.pieces_mask(chess.ROOK, not us) & ~chess.BB_SQUARES[rook]
                and attacks & chess.BB_SQUARES[rook]):
            yield Explanation(move, "queen_attacks_one_rook_and_pins_other_on_f_file",
                              ("The queen attacks both rooks. The rook facing the f-pawn is pinned to the king.",),
                              bindings=(("rook", rook),))
        if not board.attackers_mask(not us, move.from_square) & board.bishops:
            continue
        if (attacks & board.pieces_mask(chess.ROOK, us) & chess.BB_CORNERS
                and attacks & board.pieces_mask(chess.PAWN, not us) & CENTER
                and attacks & chess.BB_SQUARES[pawn]):
            yield Explanation(move, "queen_escapes_bishop_guarding_corner_rook_and_f_pawn",
                              ("The queen leaves a bishop attack to cover both the corner rook and the f-pawn.",),
                              bindings=(("pawn", pawn),))


@rule(moves=moves_by(chess.PAWN, capture=False, from_mask=chess.BB_FILE_A))
def edge_break_activates_second_rook(context, moves):
    board = context.board
    us = board.turn
    pair = exposed_f_rook(board, us)
    if not pair or not board.is_pinned(us, pair[0]):
        return
    for move in moves:
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.PAWN:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.rooks & chess.BB_CORNERS,
                                                       to_mask=chess.BB_SQUARES[move.to_square]):
                yield Explanation(move, "edge_break_activates_corner_rook_while_f_rook_pinned",
                                  ("The edge pawn can draw a capture that brings out the other rook.",),
                                  lines=((move, take, back),))


@rule(moves=moves_by(chess.ROOK, target=chess.PAWN, from_mask=chess.BB_CORNERS))
def corner_rook_joins_pinned_rook(context, moves):
    board = context.board
    us = board.turn
    pair = exposed_f_rook(board, us)
    if not pair or not board.is_pinned(us, pair[0]):
        return
    for move in moves:
        end = move.to_square
        attacks = context.child(move).attacks_mask(end)
        if (attacks & board.pieces_mask(chess.PAWN, us) and attacks & board.pieces_mask(chess.PAWN, not us)
                and not context.captures_on_landing(move)):
            yield Explanation(move, "corner_rook_takes_pawn_and_targets_another_while_f_rook_pinned",
                              ("The free rook recovers a pawn and attacks another while covering its own pawn.",),
                              bindings=(("pinned_rook", pair[0]),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def rook_on_seventh_with_f_rook(context, moves):
    board = context.board
    us = board.turn
    pair = exposed_f_rook(board, us)
    if not pair:
        return
    rook, pawn = pair
    for move in moves:
        end = move.to_square
        child = context.child(move)
        if (move.from_square == rook or pawn not in child.attacks(end)
                or not child.attacks_mask(end) & board.pieces_mask(chess.QUEEN, not us)):
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.QUEEN:
                continue
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=after.bishops, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "bishop_backed_rook_hits_queen_and_joins_attack_on_f_pawn",
                                  ("The rook attacks the queen and joins its partner against the f-pawn. A bishop backs the entry.",),
                                  lines=((move, take, back),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_clears_rook_exchange(context, moves):
    board = context.board
    us = board.turn
    corners = board.pieces_mask(chess.ROOK, not us) & chess.BB_CORNERS
    if not corners:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        file = chess.BB_FILES[chess.square_file(start)]
        rooks = board.attackers_mask(us, start) & board.rooks & file
        if not rooks or not corners & file:
            continue
        child = context.child(move)
        targets = child.attacks_mask(end) & board.pieces_mask(chess.PAWN, not us)
        if not targets or context.captures_on_landing(move):
            continue
        for take in child.generate_legal_captures(from_mask=file & board.pawns):
            after = play(child, take)
            for trade in after.generate_legal_captures(from_mask=rooks, to_mask=corners & file):
                reply = play(after, trade)
                for back in reply.generate_legal_captures(from_mask=reply.queens, to_mask=corners & file):
                    final = play(reply, back)
                    for capture in final.generate_legal_captures(from_mask=chess.BB_SQUARES[end], to_mask=targets):
                        if any(play(final, capture).generate_legal_captures(to_mask=chess.BB_SQUARES[capture.to_square])):
                            continue
                        yield Explanation(move, "bishop_clears_rook_exchange_and_targets_pawn",
                                          ("The bishop clears the file. A pawn capture allows a rook trade and bishop capture.",),
                                          lines=((move, take, trade, back, capture),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_escapes_invading_rook(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        attackers = board.attackers_mask(not us, start) & board.rooks
        if not attackers or context.captures_on_landing(move):
            continue
        child = context.child(move)
        targets = child.attacks_mask(end)
        bishops = targets & board.pieces_mask(chess.BISHOP, not us)
        pawns = targets & board.pieces_mask(chess.PAWN, us) & (chess.BB_RANK_4 if us else chess.BB_RANK_5)
        for bishop in chess.scan_forward(bishops):
            if board.attacks_mask(bishop) & attackers and pawns:
                yield Explanation(move, "queen_counterattacks_bishop_backing_rook_and_guards_flank_pawn",
                                  ("The queen escapes the rook, attacks its supporting bishop and guards a flank pawn.",),
                                  bindings=(("bishop", bishop), ("pawn", chess.lsb(pawns))))


@rule(moves=moves_by(chess.QUEEN, capture=False, to_mask=chess.BB_FILE_H))
def queen_on_edge_against_castled_king(context, moves):
    board = context.board
    us = board.turn
    king = board.king(not us)
    if king not in (chess.G1, chess.G8):
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        child = context.child(move)
        if context.captures_on_landing(move):
            continue
        attacks = child.attacks_mask(end)
        enemy = board.occupied_co[not us]
        shelter = attacks & enemy & board.pawns & chess.BB_KING_ATTACKS[king]
        if not shelter & chess.BB_FILE_H:
            continue
        if (board.attackers_mask(not us, start) & board.pawns
                and attacks & board.rooks & enemy & chess.BB_BACKRANKS):
            yield Explanation(move, "queen_evades_pawn_targeting_back_rank_rook_and_h_pawn",
                              ("The queen escapes a pawn while targeting a back-rank rook and the h-pawn.",),
                              bindings=(("target", chess.lsb(shelter & chess.BB_FILE_H)),))
        if (attacks & board.pieces_mask(chess.PAWN, us) & CENTER
                and attacks & board.pieces_mask(chess.ROOK, us) & chess.BB_FILE_F
                and board.attackers_mask(us, start) & board.bishops):
            yield Explanation(move, "queen_targets_h_pawn_guarding_center_and_f_rook",
                              ("The queen steps off the bishop diagonal to guard both the center and f-rook, targeting the h-pawn.",),
                              bindings=(("pawn", chess.lsb(shelter & chess.BB_FILE_H)),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False))
def develop_with_tempo_on_invading_rook(context, moves):
    board = context.board
    us = board.turn
    rank = chess.BB_RANK_2 if us else chess.BB_RANK_7
    rooks = board.pieces_mask(chess.ROOK, not us) & rank
    for move in moves:
        targets = chess.BB_KNIGHT_ATTACKS[move.to_square]
        if (targets & rooks and targets & board.pieces_mask(chess.PAWN, us) & CENTER
                and not context.captures_on_landing(move)):
            yield Explanation(move, "knight_develops_against_invading_rook_while_guarding_center",
                              ("The knight attacks an invading rook and defends the center.",),
                              bindings=(("rook", chess.lsb(targets & rooks)),))
