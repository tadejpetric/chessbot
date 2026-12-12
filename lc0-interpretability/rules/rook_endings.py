"""Pawn levers and rook activity with one or two pairs of rooks."""

import chess

from .core import Explanation
from .geometry import play
from .queries import CENTER, moves_by, passed_pawns
from .registry import rule


@rule(moves=moves_by(chess.PAWN, capture=False, to_mask=CENTER))
def supported_break_in_rook_ending(context, moves):
    board = context.board
    if board.queens or chess.popcount(board.rooks) != 4:
        return
    us = board.turn
    for move in moves:
        end = move.to_square
        targets = chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.PAWN, not us)
        if targets and board.attackers_mask(us, end) & board.pawns:
            yield Explanation(move, "supported_center_lever_with_four_rooks",
                              ("A supported central push challenges an opposing pawn with both rook pairs still in play.",),
                              bindings=(("target", chess.lsb(targets)),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def doubled_rooks_offer_exchange(context, moves):
    board = context.board
    us = board.turn
    if board.queens:
        return
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    for move in moves:
        start, end = move.from_square, move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        behind = board.pieces_mask(chess.ROOK, us) & home & file
        if not behind or not chess.BB_SQUARES[start] & file or chess.BB_SQUARES[start] & home:
            continue
        child = context.child(move)
        for reply in context.captures_on_landing(move):
            if child.piece_type_at(reply.from_square) != chess.ROOK:
                continue
            after = play(child, reply)
            back = chess.Move(chess.lsb(behind), end)
            if after.is_legal(back):
                yield Explanation(move, "front_rook_challenges_invading_rook",
                                  ("The front rook offers a trade while the home rook remains ready to recapture.",),
                                  lines=((move, reply, back),))


@rule(moves=moves_by(chess.PAWN, capture=False))
def reinforce_attacked_pawn_in_rook_ending(context, moves):
    board = context.board
    if board.queens or chess.popcount(board.rooks) != 4:
        return
    us = board.turn
    for move in moves:
        for pawn in chess.scan_forward(chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.PAWN, us)):
            if (board.attackers_mask(not us, pawn) & board.pawns
                    and not board.attackers_mask(us, pawn) & board.pawns):
                yield Explanation(move, "pawn_defends_attacked_pawn_with_four_rooks",
                                  ("A pawn reinforces a pawn facing an enemy pawn capture.",),
                                  bindings=(("pawn", pawn),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def attacked_rook_backs_pawn_pressure(context, moves):
    board = context.board
    if board.queens:
        return
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        if not board.attackers_mask(not us, start) & board.rooks:
            continue
        targets = context.child(move).attacks_mask(end) & board.pieces_mask(chess.PAWN, not us) & CENTER
        if targets and board.attackers_mask(us, end) & board.pawns:
            yield Explanation(move, "attacked_rook_targets_center_under_pawn_cover",
                              ("The attacked rook moves under pawn cover and attacks a central pawn.",),
                              bindings=(("pawn", chess.lsb(targets)),))


@rule(moves=moves_by(chess.KING, capture=False))
def king_defends_blockading_rook(context, moves):
    board = context.board
    if board.queens or chess.popcount(board.rooks) != 2:
        return
    us = board.turn
    for move in moves:
        end = move.to_square
        guards = chess.BB_KING_ATTACKS[end] & ~chess.BB_KING_ATTACKS[move.from_square]
        for rook in chess.scan_forward(guards & board.pieces_mask(chess.ROOK, us)):
            front = rook + (8 if us else -8)
            if (0 <= front < 64 and chess.BB_SQUARES[front] & board.pieces_mask(chess.PAWN, not us)
                    and chess.square_rank(end) == (1 if us else 6)):
                yield Explanation(move, "king_supports_blockading_rook",
                                  ("The king steps to the second rank to defend a rook blockading a pawn.",),
                                  bindings=(("rook", rook),))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_challenges_bishop(context, moves):
    board = context.board
    if board.queens or chess.popcount(board.rooks) != 2:
        return
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        bishops = board.attackers_mask(not us, start) & board.bishops
        if bishops & chess.BB_KNIGHT_ATTACKS[end] and not context.captures_on_landing(move):
            yield Explanation(move, "knight_counterattacks_chasing_bishop",
                              ("The knight attacks the bishop that chased it.",),
                              lines=((move,),))
        if not any(chess.BB_KNIGHT_ATTACKS[end] & chess.BB_SQUARES[pawn] for pawn in passed_pawns(board, us)):
            continue
        child = context.child(move)
        for reply in context.captures_on_landing(move):
            if child.piece_type_at(reply.from_square) != chess.BISHOP:
                continue
            after = play(child, reply)
            for back in after.generate_legal_captures(from_mask=after.rooks | after.kings, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "knight_covers_pawn_with_recapture",
                                  ("The knight reinforces a passed pawn. A bishop exchange allows a king or rook recapture.",),
                                  lines=((move, reply, back),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_returns_to_pawn_cover(context, moves):
    board = context.board
    if board.queens or chess.popcount(board.rooks) != 2:
        return
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        if not board.attackers_mask(us, end) & board.pawns:
            continue
        if board.attackers_mask(not us, start) & (board.rooks | board.knights):
            yield Explanation(move, "chased_bishop_returns_to_pawn_cover",
                              ("The bishop returns to pawn protection after a knight or rook attack.",),
                              lines=((move,),))
        if (chess.BB_SQUARES[start] & (chess.BB_FILE_A | chess.BB_FILE_H)
                and board.attackers_mask(us, end) & board.rooks):
            yield Explanation(move, "edge_bishop_returns_to_rook_and_pawn_cover",
                              ("The bishop leaves the rim for a square guarded by both a pawn and a rook.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.PAWN, capture=False))
def reinforce_flank_wedge(context, moves):
    board = context.board
    if board.queens or chess.popcount(board.rooks) != 2:
        return
    us = board.turn
    fifth = chess.BB_RANK_5 if us else chess.BB_RANK_4
    for move in moves:
        end = move.to_square
        advanced = chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.PAWN, us) & fifth
        for pawn in chess.scan_forward(advanced):
            threats = chess.BB_PAWN_ATTACKS[us][pawn] & board.pieces_mask(chess.PAWN, not us)
            if threats and board.attackers_mask(us, pawn) & board.pawns:
                yield Explanation(move, "pawn_adds_support_to_flank_wedge",
                                  ("A second pawn reinforces an advanced pawn in contact with an opposing pawn.",),
                                  bindings=(("pawn", pawn),))


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN))
def flank_exchange_away_from_king(context, moves):
    board = context.board
    us = board.turn
    if board.queens or chess.popcount(board.rooks) != 2:
        return
    for move in moves:
        if (chess.square_distance(move.to_square, board.king(not us)) >= 3
                and board.attackers_mask(not us, move.to_square) & board.pawns
                and chess.BB_SQUARES[move.to_square] & (chess.BB_FILE_B | chess.BB_FILE_G)):
            yield Explanation(move, "flank_exchange_far_from_king",
                              ("The pawn takes on a flank where the opposing king is too far away to recapture.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.ROOK, check=True, capture=False))
def rook_checks_exposed_king(context, moves):
    board = context.board
    if board.queens or chess.popcount(board.rooks) != 2:
        return
    for move in moves:
        if not context.captures_on_landing(move):
            yield Explanation(move, "rook_checks_safely_in_ending",
                              ("The rook gives check without allowing an immediate capture.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.KING, capture=False))
def king_aligns_behind_attacked_pawn(context, moves):
    board = context.board
    us = board.turn
    if board.queens or chess.popcount(board.rooks) != 2:
        return
    for move in moves:
        end = move.to_square
        pawn = end + (8 if us else -8)
        if not 0 <= pawn < 64 or not board.pieces_mask(chess.PAWN, us) & chess.BB_SQUARES[pawn]:
            continue
        if (board.attackers_mask(not us, pawn) & board.pawns
                and chess.square_rank(move.from_square) == chess.square_rank(end)):
            yield Explanation(move, "king_steps_behind_contested_pawn",
                              ("The king steps sideways behind a pawn in contact with an opposing pawn.",),
                              bindings=(("pawn", pawn),))
