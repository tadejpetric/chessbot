"""Preparing a rook invasion around an advanced passed pawn."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import EDGE_FILES, moves_by, passed_pawns
from ..registry import rule


def rook_knight_attack(context):
    board = context.board
    us = board.turn
    return (not board.queens and board.pieces_mask(chess.ROOK, us)
            and board.pieces_mask(chess.KNIGHT, us) and board.pawns)


@rule(when=rook_knight_attack)
def advance_to_support_knight(context):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    knights = board.pieces_mask(chess.KNIGHT, us) & seventh
    if not knights:
        return
    advance = 8 if us else -8
    for move in context.query(moves_by(chess.PAWN, capture=False)):
        end = move.to_square
        if end - move.from_square != 2 * advance or not board.attackers_mask(us, end) & board.pawns & EDGE_FILES:
            continue
        child = context.child(move)
        for knight in chess.scan_forward(knights & chess.BB_FILES[chess.square_file(end)]):
            entries = chess.BB_KNIGHT_ATTACKS[knight] & child.attacks_mask(end) & ~child.occupied
            if entries:
                yield Explanation(move, "edge_supported_double_push_covers_advanced_knight_route",
                                  ("A double push under edge-pawn protection opens a supported route for the advanced knight.",),
                                  bindings=(("knight", knight), ("entry", chess.lsb(entries))), lines=((move,),))


@rule(when=rook_knight_attack)
def knight_supports_promotion_run(context):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    sixth = chess.BB_RANK_6 if us else chess.BB_RANK_3
    for pawn in passed_pawns(board, us):
        if not chess.BB_SQUARES[pawn] & sixth:
            continue
        step = pawn + (8 if us else -8)
        for move in context.query(moves_by(chess.KNIGHT, capture=False)):
            start, end = move.from_square, move.to_square
            if (chess.BB_SQUARES[start] & seventh and board.attackers_mask(not us, start) & board.rooks
                    and board.attackers_mask(us, end) & board.pawns
                    and chess.BB_KNIGHT_ATTACKS[end] & chess.BB_SQUARES[step]):
                yield Explanation(move, "knight_escapes_rook_to_cover_passers_seventh_rank",
                                  ("The knight leaves the rook attack and covers the passer's next step from a pawn-backed square.",),
                                  bindings=(("passer", pawn), ("step", step)))
        move = chess.Move(pawn, step)
        if board.is_legal(move) and board.attackers_mask(us, step) & board.knights:
            for reply in context.captures_on_landing(move):
                if board.piece_type_at(reply.from_square) != chess.ROOK:
                    continue
                after = play(context.child(move), reply)
                for back in after.generate_legal_captures(from_mask=after.knights, to_mask=chess.BB_SQUARES[step]):
                    yield Explanation(move, "passed_pawn_reaches_seventh_with_knight_recapture",
                                      ("The pawn reaches the seventh. If a rook takes, the knight can recapture.",),
                                      lines=((move, reply, back),))


@rule(when=rook_knight_attack)
def rook_targets_seventh(context):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for move in context.query(moves_by(chess.ROOK, from_mask=chess.BB_CORNERS, capture=False)):
        end = move.to_square
        child = context.child(move)
        if not chess.BB_SQUARES[end] & chess.BB_BACKRANKS:
            continue
        for entry in chess.scan_forward(child.attacks_mask(end) & seventh & ~child.occupied):
            for pawn in chess.scan_forward(board.attackers_mask(us, entry) & board.pawns):
                if pawn in passed_pawns(board, us) and not context.captures_on_landing(move):
                    yield Explanation(move, "corner_rook_aims_at_seventh_beside_passer",
                                      ("The rook takes an open route to a seventh-rank square covered by its passer.",),
                                      bindings=(("entry", entry), ("pawn", pawn)))


@rule(moves=moves_by(chess.ROOK))
def rooks_combine_against_shelter(context, moves):
    board = context.board
    us = board.turn
    if board.queens or chess.popcount(board.pieces_mask(chess.ROOK, us)) < 2:
        return
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    invaded = board.pieces_mask(chess.ROOK, us) & seventh
    if not invaded:
        return
    king = board.king(not us)
    shelter = chess.BB_KING_ATTACKS[king] & board.pieces_mask(chess.PAWN, not us) & seventh
    for move in moves:
        start, end = move.from_square, move.to_square
        child = context.child(move)
        if chess.BB_SQUARES[start] & invaded:
            if (child.is_check() and chess.popcount(invaded) >= 2 and not board.is_capture(move)
                    and chess.square_distance(start, end) == 1 and not chess.BB_SQUARES[end] & seventh
                    and not context.captures_on_landing(move)):
                yield Explanation(move, "paired_rook_steps_off_seventh_to_check",
                                  ("One of the rooks gives check while the other stays on the seventh.",),
                                  lines=((move,),))
            continue
        if chess.BB_SQUARES[end] & shelter and child.is_check() and child.attackers_mask(us, end) & invaded:
            yield Explanation(move, "second_rook_joins_seventh_with_check_on_shelter_pawn",
                              ("The rook captures beside the king with check, joining a rook on the seventh.",),
                              lines=((move,),))
        if board.is_capture(move) or context.captures_on_landing(move):
            continue
        for pawn in chess.scan_forward(child.attacks_mask(end) & shelter):
            if board.attackers_mask(us, pawn) & invaded and chess.square_file(end) == chess.square_file(pawn):
                yield Explanation(move, "rook_switches_files_to_join_seventh_rank_attack",
                                  ("The rook adds pressure down the file to the other rook's attack beside the king.",),
                                  bindings=(("pawn", pawn),))
