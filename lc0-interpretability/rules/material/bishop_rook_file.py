"""Pawn breaks and rook exchanges along a bishop's routes."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


def alternatives_to_pawn_capture(context, move):
    board = context.board
    us = board.turn
    child = context.child(move)
    for reply in child.generate_legal_captures(to_mask=child.queens | child.knights):
        if child.piece_type_at(reply.to_square) == chess.QUEEN:
            yield Explanation(move, "bishop_pawn_break_ignores_queen_attack",
                              ("The opposing side can ignore the pawn and take the queen.",),
                              lines=((move, reply),))
        elif play(child, reply).attacks_mask(reply.to_square) & board.pieces_mask(chess.QUEEN, us):
            yield Explanation(move, "bishop_pawn_break_loses_knight_with_tempo_on_queen",
                              ("The opposing side can take a knight and attack the queen.",),
                              lines=((move, reply),))


@rule(moves=moves_by(chess.PAWN, capture=False))
def pawn_break_opens_bishop_attack(context, moves):
    board = context.board
    us = board.turn
    rooks = board.pieces_mask(chess.ROOK, not us)
    if not rooks:
        return
    for move in moves:
        end = move.to_square
        bishops = board.attackers_mask(us, end) & board.bishops
        if not bishops:
            continue
        for reply in context.captures_on_landing(move):
            if board.piece_type_at(reply.from_square) != chess.PAWN:
                continue
            after = play(context.child(move), reply)
            for back in after.generate_legal_captures(from_mask=bishops, to_mask=chess.BB_SQUARES[end]):
                targets = play(after, back).attacks_mask(end) & rooks
                for rook in chess.scan_forward(targets):
                    if chess.between(rook, end) & chess.BB_SQUARES[reply.from_square]:
                        yield from alternatives_to_pawn_capture(context, move)
                        yield Explanation(move, "pawn_break_draws_blocker_off_bishop_line_to_rook",
                                          ("Taking the pawn opens a bishop recapture with tempo on the rook.",),
                                          bindings=(("rook", rook),), lines=((move, reply, back),))


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT))
def bishop_removes_knight_beside_shelter(context, moves):
    board = context.board
    us = board.turn
    king = board.king(not us)
    shelter = chess.BB_KING_ATTACKS[king]
    for move in moves:
        end = move.to_square
        child = context.child(move)
        targets = child.attacks_mask(end) & board.occupied_co[not us]
        if not (targets & board.rooks and targets & shelter & board.pawns):
            continue
        for reply in context.captures_on_landing(move):
            if chess.BB_SQUARES[reply.from_square] & shelter & board.queens:
                yield Explanation(move, "bishop_takes_knight_attacking_rook_and_king_shelter",
                                  ("The bishop takes a knight and hits the rook and a shelter pawn.",
                                   "A queen recapture draws the queen away from the king."),
                                  lines=((move, reply),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def chased_bishop_connects_rooks(context, moves):
    board = context.board
    us = board.turn
    rooks = board.pieces_mask(chess.ROOK, us)
    if chess.popcount(rooks) < 2:
        return
    for move in moves:
        attackers = board.attackers_mask(not us, move.from_square)
        if not (attackers & board.rooks and attackers & board.knights):
            continue
        covered = context.child(move).attacks_mask(move.to_square)
        if chess.popcount(covered & rooks) >= 2 and not context.captures_on_landing(move):
            yield Explanation(move, "bishop_escapes_rook_and_knight_to_cover_both_rooks",
                              ("The bishop escapes a double attack and guards both rooks.",), lines=((move,),))


@rule(moves=moves_by(chess.ROOK, target=chess.ROOK, to_mask=chess.BB_BACKRANKS))
def rook_exchanges_before_bishop_recapture(context, moves):
    board = context.board
    if board.queens:
        return
    for move in moves:
        for reply in context.captures_on_landing(move):
            if board.piece_type_at(reply.from_square) != chess.ROOK:
                continue
            after = play(context.child(move), reply)
            if not after.is_check() or after.rooks.bit_count() != 1:
                continue
            for back in after.generate_legal_captures(from_mask=after.bishops, to_mask=chess.BB_SQUARES[move.to_square]):
                yield Explanation(move, "rook_liquidates_back_rank_with_bishop_recapture",
                                  ("The rook trade allows a bishop to remove the last rook in answer to check.",),
                                  lines=((move, reply, back),))


@rule(moves=moves_by(chess.BISHOP, target=chess.PAWN))
def choose_bishop_over_rook(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        rooks = board.attackers_mask(us, end) & board.rooks & file
        if not rooks or context.captures_on_landing(move):
            continue
        child = context.child(move)
        targets = child.attacks_mask(end) & board.pieces_mask(chess.PAWN, not us) & CENTER
        for pawn in chess.scan_forward(targets):
            knights = child.attackers_mask(not us, pawn) & child.knights & file
            if not knights:
                continue
            for rook in chess.scan_forward(rooks):
                alternative = chess.Move(rook, end)
                if board.is_legal(alternative):
                    yield Explanation(move, "bishop_capture_adds_pressure_on_knight_defended_center_with_rook_behind",
                                      ("Both the bishop and rook can take. The bishop attacks a central pawn"
                                       " whose defending knight lies on the rook's file.",),
                                      bindings=(("pawn", pawn), ("knight", chess.lsb(knights))),
                                      lines=((move,), (alternative,)))
