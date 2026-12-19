"""Defending the pawns around a knight outpost."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.QUEEN, capture=False))
def counterattack_knight_and_center(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        knights = board.attackers_mask(not us, move.from_square) & board.knights
        if not knights or context.captures_on_landing(move):
            continue
        targets = context.child(move).attacks_mask(move.to_square)
        pawns = targets & board.pieces_mask(chess.PAWN, not us) & CENTER
        if (pawns and targets & knights and board.attackers_mask(us, move.to_square) & board.pawns
                and chess.square_file(move.to_square) == chess.square_file(board.king(not us))):
            yield Explanation(move, "queen_counterattacks_knight_and_center_pawn",
                              ("The queen moves to the enemy king file, escapes a knight and attacks both it and a central pawn.",),
                              bindings=(("knight", chess.lsb(targets & knights)), ("pawn", chess.lsb(pawns))))


@rule(moves=moves_by(chess.BISHOP, capture=False, from_mask=chess.BB_BACKRANKS))
def bishop_develops_against_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        child = context.child(move)
        targets = child.attacks_mask(move.to_square)
        knights = targets & board.pieces_mask(chess.KNIGHT, not us)
        pawns = targets & board.pieces_mask(chess.PAWN, us) & (chess.BB_RANK_5 if us else chess.BB_RANK_4)
        if knights and pawns and not context.captures_on_landing(move):
            yield Explanation(move, "bishop_develops_against_knight_guarding_advanced_pawn",
                              ("The bishop develops with an attack on a knight while guarding an advanced pawn.",),
                              bindings=(("knight", chess.lsb(knights)), ("pawn", chess.lsb(pawns))))


def supported_invaders(context):
    board = context.board
    us = board.turn
    rank = chess.BB_RANK_4 if us else chess.BB_RANK_5
    return tuple(n for n in chess.scan_forward(board.pieces_mask(chess.KNIGHT, not us) & CENTER & rank)
                 if board.attackers_mask(not us, n) & board.pawns)


@rule(when=supported_invaders)
def corner_rook_guards_fork_target(context):
    board = context.board
    us = board.turn
    for knight in context.query(supported_invaders):
        pawns = chess.BB_KNIGHT_ATTACKS[knight] & board.pieces_mask(chess.PAWN, us)
        for move in context.query(moves_by(chess.ROOK, from_mask=chess.BB_CORNERS, capture=False)):
            child = context.child(move)
            for take in child.generate_legal_captures(from_mask=chess.BB_SQUARES[knight], to_mask=pawns):
                after = play(child, take)
                retake = chess.Move(move.to_square, take.to_square)
                if (after.attacks_mask(take.to_square) & after.pieces_mask(chess.ROOK, us) & chess.BB_BACKRANKS
                        and after.is_legal(retake) and take.to_square not in board.attacks(move.from_square)):
                    yield Explanation(move, "corner_rook_covers_pawn_before_knight_fork",
                                      ("The corner rook can take the invading knight if it captures a pawn attacking a back-rank rook.",),
                                      lines=((move, take, retake),))


@rule(when=supported_invaders)
def queen_steps_out_of_pawn_tempo(context):
    board = context.board
    us = board.turn
    for knight in context.query(supported_invaders):
        square = chess.BB_SQUARES[knight]
        if not board.attackers_mask(us, knight) & board.bishops:
            continue
        for move in context.query(moves_by(chess.QUEEN, capture=False)):
            start, end = move.from_square, move.to_square
            if (not chess.BB_PAWN_ATTACKS[not us][knight] & chess.BB_SQUARES[start]
                    or context.captures_on_landing(move)):
                continue
            child = context.child(move)
            attacks = child.attacks_mask(end)
            if (attacks & square and attacks & board.pieces_mask(chess.PAWN, us) & chess.BB_KNIGHT_ATTACKS[knight]
                    & chess.BB_FILES[chess.square_file(end)]
                    and not chess.BB_PAWN_ATTACKS[not us][knight] & chess.BB_SQUARES[end]):
                yield Explanation(move, "queen_keeps_pressure_on_outpost_and_covers_attacked_pawn",
                                  ("The queen still attacks the knight and covers a pawn it attacks, off the pawn recapture diagonal.",),
                                  bindings=(("knight", knight),))
            if chess.BB_SQUARES[end] & EDGE_FILES and attacks & board.pieces_mask(chess.PAWN, not us) & EDGE_FILES:
                yield Explanation(move, "queen_leaves_outpost_recapture_diagonal_targeting_edge_pawn",
                                  ("The queen leaves the pawn recapture diagonal and attacks an edge pawn.",),
                                  bindings=(("knight", knight),))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_targets_edge_from_rook_file(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & EDGE_FILES & board.pieces_mask(chess.PAWN, not us)
        if not targets or context.captures_on_landing(move):
            continue
        file = chess.BB_FILES[chess.square_file(start)]
        for knight in context.query(supported_invaders):
            if (file & chess.BB_SQUARES[knight] and board.attackers_mask(not us, knight) & board.rooks & file
                    and chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.BISHOP, us)):
                yield Explanation(move, "knight_leaves_rook_file_covering_bishop_and_attacking_edge_pawn",
                                  ("The knight leaves the rook file and covers a bishop while attacking an edge pawn.",),
                                  bindings=(("knight", knight), ("pawn", chess.lsb(targets))))
